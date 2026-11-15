# Test sets: Swap, Update, Fresh, Web QA

`newinfo_testsets.zip` holds the four test sets of new information built for the paper *How Does Soft Context
Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training* (1,000 / 266 / 914 / 1,000
questions, each with its gold passage, five-passage version and quality labels; CC BY-SA 4.0).

**Password: `newinfo-not-for-training`**

The zip is password-protected only to keep the test items out of web-crawled training data. Please do not
re-upload the unzipped files in plain text. Format and license are described in the README inside the zip.

Rebuild from the source files: `python release/build_release.py` (deterministic; sha256 of the zip is
`23dbf93e62df6a0f00883f37fc3089ab684e688e5247225b977f8e43d652969e`).
