# Julia instruction datasets

Place reviewed JSONL instruction records in this directory only after checking their source terms and removing secrets and unnecessary personal information.

- Follow [the teaching curriculum](../../docs/TEACHING_CURRICULUM.md).
- Follow [the record format](../../docs/TEACHING_DATA_FORMAT.md).
- Validate records against [the JSON Schema](../../schemas/instruction-record.schema.json).
- Keep train, validation, and test records separate.
- Do not commit large corpora, private chat exports, credentials, or personal phone data.
- The current model training entry point does not yet consume these records. A supervised instruction-tuning pipeline is a required future implementation.
