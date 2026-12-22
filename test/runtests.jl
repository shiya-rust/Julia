using Test, JuliaAI

@testset "JuliaAI foundations" begin
    text = "alpha beta alpha gamma"
    tok = train_tokenizer(text; vocab_size=16)
    @test encode(tok, "alpha beta") == [tok.vocab["alpha"], tok.vocab["beta"]]
    @test decode(tok, encode(tok, "alpha beta")) == "alpha beta"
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
    model = Transformer(cfg)
    @test size(model([1,2,3])) == (16,3)
    @test parameter_count(model) > 0
end
