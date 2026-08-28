# Mission: Understand Vocal and Instrumental Separation

## Why
Build enough mental understanding to judge vocal-removal websites intelligently and later reproduce a basic two-output split in Python without treating the model as a mysterious black box.

## Success looks like
- Explain how training data with isolated stems teaches a separator.
- Explain the role of waveforms, spectrograms, and learned masks.
- Describe what happens to a new song from upload to two output files.
- Recognize why the separated tracks contain leakage or artifacts.
- Map the process to a small pretrained-model Python workflow.

## Constraints
- Teach concepts before code.
- Stay with two outputs: vocals and instrumental/accompaniment.
- Keep Python introductory and postpone model training details.

## Out of scope
- Separating individual drums, bass, piano, or guitar stems.
- Training a separator from scratch.
- Detailed neural-network mathematics or production deployment.
