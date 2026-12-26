using JuliaAI

const DEVICE_DATA = [
    ("data/device/discord/train.jsonl", "train", "discord"),
    ("data/device/messenger/train.jsonl", "train", "messenger"),
    ("data/device/validation.jsonl", "validation", "shared")
]

const ALLOWED_DEVICE_TOOLS = Set([
    "android.launch_app",
    "android.observe_screen",
    "android.tap_element",
    "android.scroll_container",
    "android.type_into_focused_field",
    "android.wait",
    "android.request_user_confirmation"
])

function validate_device_data()
    seen = Set{String}()
    total = 0

    for (path, split, app) in DEVICE_DATA
        records = load_instruction_records(path; expected_split=split)

        for record in records
            id = String(record["id"])
            id in seen && error("Duplicate device instruction id across files: $id")
            push!(seen, id)

            record["source"] == "synthetic" ||
                error("Device starter corpus must contain synthetic examples only: $id")

            for tool in record["tools_allowed"]
                tool in ALLOWED_DEVICE_TOOLS ||
                    error("Unapproved device tool $tool in record $id")
            end

            total += 1
        end

        println("PASS $path: $(length(records)) records ($app / $split)")
    end

    println("Device instruction data valid: $total records; unique IDs; synthetic sources; approved tool names.")
    return total
end

validate_device_data()
