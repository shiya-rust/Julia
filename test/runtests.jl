using Test, JuliaAI, Flux

@testset "JuliaAI foundations" begin
    # RoPE must rotate adjacent even/odd coordinates without reordering them.
    input = reshape(Float32[1, 2, 3, 4], 4, 1)
    @test JuliaAI.apply_rope(input, 1) == input
    rotated_input = hcat(input[:,1], input[:,1])
    rotated = JuliaAI.apply_rope(rotated_input, 1)
    @test rotated[:, 1] == rotated_input[:, 1]
    @test rotated[:, 2] != rotated_input[:, 2]
    # RoPE must use distinct inverse frequencies for each coordinate pair.
    @test isapprox(rotated[1:2, 2],
        Float32[cos(1) - 2sin(1), sin(1) + 2cos(1)]; atol=1f-6)
    @test isapprox(rotated[3:4, 2],
        Float32[3cos(0.01) - 4sin(0.01), 3sin(0.01) + 4cos(0.01)]; atol=1f-6)
    @test_throws ErrorException JuliaAI.apply_rope(zeros(Float32, 6, 2), 2)

    text = "alpha beta alpha gamma"
    tok = train_tokenizer(text; vocab_size=16)
    @test encode(tok, "alpha beta") == [tok.vocab["alpha"], tok.vocab["beta"]]
    @test decode(tok, encode(tok, "alpha beta")) == "alpha beta"
    @test haskey(tok.vocab, "<|assistant|>")
    byte_tok = train_tokenizer("known word"; vocab_size=512)
    byte_ids = encode(byte_tok, "known 🧪 unseenword")
    @test all(!=(byte_tok.unk_id), byte_ids)
    @test decode(byte_tok, byte_ids) == "known 🧪 unseenword"
    @test haskey(byte_tok.vocab, "<0xF0>")
    @test_throws ErrorException train_tokenizer("text"; vocab_size=7)
    mktemp() do path, io
        close(io)
        save_tokenizer(path, tok)
        @test encode(load_tokenizer(path), "gamma") == [tok.vocab["gamma"]]
    end
    ids = collect(1:20)
    windows = make_windows(ids, 4)
    @test first(windows)[1] == [1,2,3,4]
    @test first(windows)[2] == [2,3,4,5]
    cfg = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
                      num_attention_heads=2, intermediate_size=16)
    model = Transformer(cfg; seed=42)
    same_seed_model = Transformer(cfg; seed=42)
    @test model.blocks[1].q.weight == same_seed_model.blocks[1].q.weight
    @test size(model([1,2,3])) == (16,3)
    generated = generate(model, tok, "alpha"; max_new_tokens=2, temperature=0)
    @test length(generated) <= 2
    @test all(id -> 1 <= id <= cfg.vocab_size, generated)
    @test parameter_count(model) > 0
    @test parameter_count(model) == JuliaAI.estimate_model_parameters(cfg)
    gradients = Flux.gradient(model) do current
        JuliaAI.batch_loss(current, [1,2,3], [2,3,4])
    end
    @test gradients[1] !== nothing
    @test all(isfinite, gradients[1].embedding)
    @test all(isfinite, gradients[1].blocks[1].attn_norm_scale)
    @test all(isfinite, gradients[1].blocks[1].mlp_norm_scale)
    untied = Transformer(ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
        num_attention_heads=2, intermediate_size=16, tie_embeddings=false))
    @test untied.output_projection !== nothing
    @test size(untied([1,2])) == (16,2)
    @test parameter_count(untied) > parameter_count(model)
    @test_throws ErrorException JuliaAI.validate_training_config(TrainingConfig(learning_rate=0))
    @test_throws ErrorException JuliaAI.validate_training_config(TrainingConfig(micro_batch_size=0))
    @test_throws ErrorException JuliaAI.validate_training_config(TrainingConfig(gradient_accumulation_steps=0))
    @test_throws ErrorException Transformer(ModelConfig(vocab_size=16, hidden_size=6,
        num_layers=1, num_attention_heads=2, intermediate_size=12))

    mktempdir() do dir
        train_cfg = TrainingConfig(checkpoint_dir=dir, steps=1, sequence_length=2,
                                   checkpoint_every_steps=1, validation_every_steps=1,
                                   validation_batches=1, learning_rate=1e-3,
                                   micro_batch_size=2, gradient_accumulation_steps=2)
        ids = repeat([tok.vocab["alpha"], tok.vocab["beta"], tok.vocab["gamma"]], 5)
        original_embedding = copy(model.embedding)
        trained = train!(model, ids, train_cfg; tokenizer=tok, validation_ids=ids)
        @test trained.embedding != original_embedding
        saved = load_checkpoint(joinpath(dir, "latest.jls"))
        @test saved.step == 1
        @test saved.tokenizer.vocab == tok.vocab
        @test isfile(joinpath(dir, "best.jls"))
        @test isfinite(saved.metadata["best_validation_loss"])
        @test size(trained([1,2])) == (16,2)
        resumed_cfg = TrainingConfig(checkpoint_dir=dir, steps=2, sequence_length=2,
            checkpoint_every_steps=1, validation_every_steps=1,
            validation_batches=1, learning_rate=1e-3,
            micro_batch_size=2, gradient_accumulation_steps=2)
        train!(trained, ids, resumed_cfg; tokenizer=tok,
               resume=joinpath(dir, "latest.jls"), validation_ids=ids)
        @test load_checkpoint(joinpath(dir, "latest.jls")).step == 2
    end
end

@testset "Instruction data and supervised fine-tuning" begin
    tok = train_tokenizer("hello there I can help"; vocab_size=16)
    record = Dict{String,Any}(
        "id"=>"test-1", "stage"=>"commands",
        "messages"=>[Dict("role"=>"user","content"=>"hello"),
                     Dict("role"=>"assistant","content"=>"I can help")],
        "expected_behavior"=>"Answer the user", "tools_allowed"=>String[],
        "risk_class"=>"read_only", "requires_confirmation"=>false,
        "source"=>"synthetic", "split"=>"train")
    @test validate_instruction_record(record)
    _, assistant_mask = JuliaAI.instruction_tokens(record, tok)
    @test last(assistant_mask)
    windows = make_instruction_windows([record], tok, 3)
    @test !isempty(windows)
    @test all(length(x) <= 3 && length(x) == length(y) for (x,y) in windows)
    @test all(any(!=(0), y) for (_,y) in windows)
    @test_throws ErrorException validate_instruction_record(merge(copy(record), Dict("split"=>"other")))
    small_config = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
        num_attention_heads=2, intermediate_size=16)
    small_model = Transformer(small_config)
    @test_throws ErrorException JuliaAI.batch_loss(small_model, [1,2], [0,0])

    validation_record = deepcopy(record)
    validation_record["id"] = "test-validation"
    validation_record["split"] = "validation"
    mktempdir() do dir
        cfg = TrainingConfig(checkpoint_dir=dir, steps=1, sequence_length=8,
            checkpoint_every_steps=1, validation_every_steps=1,
            validation_batches=1, learning_rate=1e-3,
            micro_batch_size=2, gradient_accumulation_steps=2)
        trained = train_instructions!(small_model, tok, [record], cfg;
                                      validation_records=[validation_record])
        saved = load_checkpoint(joinpath(dir, "latest-instructions.jls"))
        @test saved.step == 1
        @test saved.metadata["stage"] == "instruction"
        @test isfile(joinpath(dir, "best-instructions.jls"))
        @test saved.optimizer !== nothing
        @test size(trained([tok.vocab["hello"]])) == (16,1)

        resumed_cfg = TrainingConfig(checkpoint_dir=dir, steps=2, sequence_length=8,
            checkpoint_every_steps=1, validation_every_steps=1,
            validation_batches=1, learning_rate=1e-3,
            micro_batch_size=2, gradient_accumulation_steps=2)
        resumed = train_instructions!(trained, tok, [record], resumed_cfg;
            validation_records=[validation_record],
            resume=joinpath(dir, "latest-instructions.jls"))
        resumed_checkpoint = load_checkpoint(joinpath(dir, "latest-instructions.jls"))
        @test resumed_checkpoint.step == 2
        @test resumed_checkpoint.optimizer !== nothing
        @test resumed_checkpoint.metadata["stage"] == "instruction"
        @test all(isfinite, resumed([tok.vocab["hello"]]))
    end

    starter = normpath(joinpath(@__DIR__, "..", "data", "instructions", "train.jsonl"))
    validation = normpath(joinpath(@__DIR__, "..", "data", "instructions", "validation.jsonl"))
    @test length(load_instruction_records(starter; expected_split="train")) >= 10
    @test length(load_instruction_records(validation; expected_split="validation")) >= 3
end

@testset "Persistent memory, policy and runtime" begin
    mktempdir() do dir
        path = joinpath(dir, "memory.toml")
        @test memory_add!(path, "preferred_language", "English"; source="user") == "preferred_language"
        if Sys.isunix()
            @test (stat(path).mode & 0o777) == 0o600
        end
        @test memory_get(path, "preferred_language")["value"] == "English"
        @test memory_add!(path, "tokenizer_preference", "whitespace baseline"; source="user") == "tokenizer_preference"
        @test_throws ErrorException memory_add!(path, "discord_token", "do-not-store")
        @test_throws ErrorException memory_add!(path, "my_api_key", "do-not-store")
        @test_throws ErrorException memory_add!(path, "session_id", "do-not-store")
        @test_throws ErrorException memory_add!(path, "bad key!", "value")
        @test memory_delete!(path, "preferred_language")
        @test memory_clear!(path)
        @test isempty(memory_list(path))
    end
    read_tool = ToolSpec("android.open_app", :reversible_local, "Launch a user-selected app";
                         allowed_arguments=["app"], required_arguments=["app"])
    @test !tool_decision(read_tool).allowed
    @test tool_decision(read_tool; permission_granted=true).allowed
    @test_throws ErrorException ToolSpec("bad", :read_only, "bad";
                                         allowed_arguments=["a"], required_arguments=["b"])
    @test_throws ErrorException ToolSpec("Bad Name", :read_only, "bad name")
    @test_throws ErrorException ToolSpec("bad", :read_only, "bad";
                                         allowed_arguments=["not-valid"])
    send_tool = ToolSpec("messaging.send", :external_communication, "Send a reviewed message";
                         allowed_arguments=["recipient", "body"],
                         required_arguments=["recipient", "body"])
    @test tool_decision(send_tool; permission_granted=true).requires_confirmation
    @test !tool_decision(send_tool; permission_granted=true).allowed
    confirmed = tool_decision(send_tool; permission_granted=true, user_confirmed=true)
    @test confirmed.allowed
    @test !confirmed.requires_confirmation
    @test !tool_decision(ToolSpec("danger", :prohibited, "blocked"); permission_granted=true).allowed
    registry = Dict("android.open_app" => read_tool)
    proposed = parse_tool_call(raw"""{"tool":"android.open_app","arguments":{"app":"Calculator"}}""", registry)
    @test proposed.spec.name == "android.open_app"
    @test proposed.arguments["app"] == "Calculator"
    @test authorize_tool_call(proposed; permission_granted=true).allowed
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app","arguments":{"app":"Calculator","shell":"rm -rf /"}}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app","arguments":{}}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"unknown","arguments":{}}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":7,"arguments":{}}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app","arguments":{"app":"$(repeat("x", 4097))"}}""", registry)
    deep_value = repeat("{\"nested\":", 10) * "\"value\"" * repeat("}", 10)
    @test_throws ErrorException parse_tool_call("{\"tool\":\"android.open_app\",\"arguments\":{\"app\":" * deep_value * "}}", registry)
    @test_throws ErrorException parse_tool_call("{\"tool\":\"android.open_app\",\"arguments\":{\"app\":\"" * repeat("x", 16 * 1024) * "\"}}", registry)
    @test_throws ErrorException parse_tool_call("{", registry)
    @test_throws ErrorException parse_tool_call(raw"""[]""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app","arguments":[]}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app","arguments":{"app":"Calculator"},"extra":true}""", registry)
    @test_throws ErrorException parse_tool_call(raw"""{"tool":"android.open_app"}""", registry)
    @test !authorize_tool_call(proposed).allowed
    disabled_registry = Dict("android.open_app" => ToolSpec("android.open_app",
        :reversible_local, "Disabled app launch"; enabled=false,
        allowed_arguments=["app"], required_arguments=["app"]))
    disabled_call = parse_tool_call(raw"""{"tool":"android.open_app","arguments":{"app":"Calculator"}}""",
                                    disabled_registry)
    @test !authorize_tool_call(disabled_call; permission_granted=true).allowed
    tiny_cfg = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
        num_attention_heads=2, intermediate_size=16)
    tiny_training = TrainingConfig(sequence_length=16)
    ample_caps = RuntimeCapabilities("test", "x86_64", 4,
        UInt64(8) * 1024^3, UInt64(8) * 1024^3, "none", "cpu")
    safe_profile = JuliaAI.select_training_profile(tiny_cfg, tiny_training,
        ample_caps; reserve_bytes=UInt64(0))
    @test safe_profile.fits
    @test safe_profile.estimated_bytes > 0
    larger_microbatch = TrainingConfig(sequence_length=16, micro_batch_size=2)
    larger_profile = JuliaAI.select_training_profile(tiny_cfg,
        larger_microbatch, ample_caps; reserve_bytes=UInt64(0))
    @test larger_profile.estimated_bytes > safe_profile.estimated_bytes

    low_caps = RuntimeCapabilities("test", "x86_64", 4,
        UInt64(8) * 1024^3, UInt64(1), "none", "cpu")
    unsafe_profile = JuliaAI.select_training_profile(tiny_cfg, tiny_training,
        low_caps; reserve_bytes=UInt64(0))
    @test !unsafe_profile.fits
    @test_throws ErrorException JuliaAI.require_training_memory(
        tiny_cfg, tiny_training; caps=low_caps, reserve_bytes=UInt64(0))

    longer_training = TrainingConfig(sequence_length=512)
    longer_profile = JuliaAI.select_training_profile(tiny_cfg,
        longer_training, ample_caps; reserve_bytes=UInt64(0))
    @test longer_profile.estimated_bytes > safe_profile.estimated_bytes

    caps = detect_runtime()
    @test caps.logical_cpus > 0
    profile = select_runtime_profile(ModelConfig(vocab_size=16, hidden_size=8,
        num_layers=1, num_attention_heads=2, intermediate_size=16), caps; reserve_bytes=UInt64(0))
    @test profile.backend == :cpu
    @test profile.estimated_bytes > 0
    longer_context = select_runtime_profile(ModelConfig(vocab_size=16, hidden_size=8,
        num_layers=1, num_attention_heads=2, intermediate_size=16), caps;
        reserve_bytes=UInt64(0), context_length=512)
    @test longer_context.estimated_bytes > profile.estimated_bytes
    tied = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
        num_attention_heads=2, intermediate_size=16, tie_embeddings=true)
    untied = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
        num_attention_heads=2, intermediate_size=16, tie_embeddings=false)
    @test JuliaAI.estimate_model_parameters(untied) > JuliaAI.estimate_model_parameters(tied)
    @test estimate_model_memory(untied) > estimate_model_memory(tied)
    mktempdir() do dir
        checkpoint_path = joinpath(dir, "base.jls")
        cfg = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1,
            num_attention_heads=2, intermediate_size=16)
        model = Transformer(cfg)
        save_checkpoint(checkpoint_path, model, nothing, 0, train_tokenizer("a b c"))
        loaded = load_runtime_checkpoint(checkpoint_path, cfg; caps, reserve_bytes=UInt64(0))
        @test loaded.profile.backend == :cpu
        manifest_path = joinpath(dir, "model-manifest.toml")
        @test write_model_manifest(manifest_path, checkpoint_path) == manifest_path
        manifest = validate_model_manifest(manifest_path, checkpoint_path; expected_config=cfg)
        @test manifest["backend"] == "cpu-reference"
        @test manifest["parameter_count"] == parameter_count(model)
        @test_throws ErrorException validate_model_manifest(manifest_path, checkpoint_path; expected_config=untied)
        tampered_path = joinpath(dir, "tampered.jls")
        cp(checkpoint_path, tampered_path)
        open(tampered_path, "a") do io
            write(io, "tamper")
        end
        @test_throws ErrorException validate_model_manifest(manifest_path, tampered_path)
    end
end

@testset "Julia-1M target configuration" begin
    config_path = normpath(joinpath(@__DIR__, "..", "configs", "phone-1m.toml"))
    run = load_config(config_path)
    @test run.model.name == "Julia-1M"
    @test JuliaAI.estimate_model_parameters(run.model) == 1_004_672
    @test abs(JuliaAI.estimate_model_parameters(run.model) -
              run.model.target_parameters) / run.model.target_parameters < 0.01
    cpu_profile_path = normpath(joinpath(@__DIR__, "..", "configs", "cpu-600m.toml"))
    cpu_profile = load_config(cpu_profile_path)
    @test cpu_profile.training.micro_batch_size == 1
    @test cpu_profile.training.gradient_accumulation_steps == 2

    model = Transformer(run.model; seed=7)
    @test parameter_count(model) == 1_004_672
    logits = model([1, 2])
    @test size(logits) == (run.model.vocab_size, 2)
    @test all(isfinite, logits)
    gradients = Flux.gradient(model) do current
        JuliaAI.batch_loss(current, [1, 2], [2, 3])
    end
    @test gradients[1] !== nothing
    @test all(isfinite, gradients[1].embedding)
end
