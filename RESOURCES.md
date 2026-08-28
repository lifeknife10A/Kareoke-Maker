# Vocal and Instrumental Separation Resources

## Knowledge

- [Spleeter paper and implementation notes — Deezer Research](https://github.com/deezer/spleeter/blob/master/paper.md)
  Primary description of a spectrogram-based U-Net that learns soft masks from isolated source targets. Use for: understanding the classic AI-plus-spectrogram pipeline.
- [MUSDB18 dataset — SigSep](https://sigsep.github.io/datasets/musdb.html)
  Official description of a standard benchmark containing mixtures and isolated vocals, drums, bass, and accompaniment stems. Use for: seeing what supervised training data actually looks like.
- [Music Source Separation in the Waveform Domain — Défossez et al.](https://arxiv.org/abs/1911.13254)
  Primary Demucs paper showing that a neural network can estimate sources directly from waveforms instead of relying only on magnitude-spectrogram masks. Use for: understanding the time-domain family.
- [Hybrid Spectrogram and Waveform Source Separation — Défossez](https://arxiv.org/abs/2111.03600)
  Primary Hybrid Demucs paper combining temporal and spectral processing. Use for: understanding why modern systems need not choose only one representation.
- [Hybrid Transformers for Music Source Separation — Rouard, Massa, and Défossez](https://arxiv.org/abs/2211.08553)
  Primary HT Demucs paper describing cross-domain attention, training-data scale, context, and augmentation. Use for: understanding a modern hybrid separator.
- [Demucs source code and usage — Meta Research archive](https://github.com/facebookresearch/demucs)
  Released implementation and pretrained models, including two-stem vocal output. Use for: mapping the concepts to a small Python experiment.
- [demucs-infer — maintained inference package](https://github.com/openmirlab/demucs-infer)
  A current inference-only package that loads the official Demucs checkpoints and includes an Apple-Silicon MLX backend. Use for: reproducing our M4 experiment without relying on the archived original package environment.
- [Official HT Demucs listening samples — model authors](https://ai.honu.io/papers/htdemucs/index.html)
  Mixture, ground-truth stems, and outputs from several Demucs variants on the same songs. Use for: direct listening comparisons rather than relying only on a score.
- [Hybrid Demucs tutorial — PyTorch Audio](https://docs.pytorch.org/audio/master/tutorials/hybrid_demucs_tutorial.html)
  Official runnable example with chunking, a Creative Commons test song, output audio, SDR evaluation, and a 319 MB checkpoint download. Use for: a reproducible sample and practical resource scale.
- [Mel-Band RoFormer for Music Source Separation](https://arxiv.org/abs/2310.01809)
  Primary paper on overlapping mel-band representations and time/frequency Transformer modeling. Use for: understanding a newer model family that reported stronger vocal separation than BS-RoFormer on MUSDB18HQ.
- [Music Source Separation with Band-Split RoPE Transformer](https://arxiv.org/abs/2309.02612)
  Primary BS-RoFormer paper and SDX23 system description. Use for: understanding modern multi-band complex-spectrogram mask estimation.
- [MelBand-RoFormer inference package](https://github.com/openmirlab/melband-roformer-infer)
  Maintained inference implementation with vocal/instrumental checkpoints and an Apple-Silicon backend. Use for: the next local A/B test against HT Demucs; model weights are community-trained and must be identified separately from the academic architecture.
- [Differentiable consistency constraints for source estimates](https://arxiv.org/abs/1811.08521)
  Primary paper explaining mixture consistency: estimated sources should add back to the input. Use for: understanding residual allocation and why `mixture - vocals` differs from adding independently estimated non-vocal stems.
- [ITU-R BS.1770](https://www.itu.int/rec/R-REC-BS.1770)
  Official algorithm for programme loudness and true-peak measurement. Use for: avoiding the mistake of treating a sample peak or one short chunk as perceived loudness.
- [EBU Loudness](https://tech.ebu.ch/loudness/)
  Practical description of momentary, short-term, and integrated loudness measurements. Use for: choosing a time scale for smooth level analysis instead of normalizing every small block.
- [DiCoSe: Diffusion consistency models for source-separation refinement](https://github.com/Russell-Izadi-Bose/DiCoSe)
  Official research implementation of iterative consistency-based refinement. Use for: understanding a possible higher-quality research direction; it is not currently a turn-key Mac application.
- [Multi-Stage Music Source Restoration](https://arxiv.org/abs/2603.04032)
  Research pipeline that follows source separation with instrument-specific restoration. Use for: understanding why a second restoration stage can repair artifacts that ordinary gain cannot.
- [Multi-Source Diffusion Models for Simultaneous Music Generation and Separation](https://arxiv.org/abs/2302.02257)
  Research on generative source imputation. Use for: distinguishing reconstruction of missing musical content from ordinary source separation and level correction.
- [How LALAL.AI describes its separator](https://www.lalal.ai/blog/how-lalal-ai-works-and-how-to-improve-the-splitting-results/)
  Company explanation of its network producing source-placement information followed by a reconstruction algorithm. Use for: understanding the disclosed commercial pipeline while treating performance language as vendor claims.
- [Andromeda announcement — LALAL.AI](https://www.lalal.ai/blog/andromeda-audio-transformer-neural-network/)
  Current company description of its 2026 separator generation, expanded training data, and combined signal-processing/neural-network work. Use for: current product context, not independent validation.
- [Cassiopeia and Phoenix technical overview — LALAL.AI](https://www.lalal.ai/blog/phoenix-neural-network-vocal-separation/)
  Company description of segment processing and complex-valued amplitude-and-phase estimation. Use for: seeing technical directions disclosed for earlier proprietary generations.
- [Vocal-remover.ai product page](https://vocal-remover.ai/)
  The service says it runs a neural network server-side and returns vocals plus instrumental, but does not identify an architecture, dataset, paper, or weights. Use for: demonstrating the limit of what can be responsibly inferred from a product page.
- [Google Research Sound Separation repository](https://github.com/google-research/sound-separation)
  Archived official codebase with the FUSS baseline, MixIT training code, and downloadable checkpoints for general sound separation. Use for: distinguishing universal sound separation from named music-stem separation.
- [Universal Sound Separation — Google Research](https://research.google/pubs/universal-sound-separation/)
  Primary paper on separating mixtures of arbitrary sound types with learned masks. Use for: Google's closest conceptual work to a general-purpose separator.
- [Mixture Invariant Training — Google Research](https://research.google/pubs/unsupervised-sound-separation-using-mixture-invariant-training/)
  Primary paper describing training from mixtures of mixtures without isolated ground-truth sources. Use for: an important alternative to supervised stem training.
- [OpenAI Audio API](https://platform.openai.com/docs/api-reference/audio)
  Official public audio functions covering transcription, translation, and speech generation. Use for: verifying that OpenAI does not currently expose a source-separation endpoint.
- [OpenAI Jukebox](https://openai.com/index/jukebox/)
  Released music-generation weights and code. Use for: distinguishing music generation from music separation.
- [Anthropic research index](https://www.anthropic.com/research)
  Official publication index centered on alignment, interpretability, societal impacts, and frontier evaluations. Use for: checking the absence of a published Anthropic audio-separation line without inferring internal work.
- [Claude API file/content support](https://platform.claude.com/docs/en/build-with-claude/files)
  Official supported content-block and file-type documentation. Use for: distinguishing code-execution access to a binary audio file from a native audio separator model.

## Wisdom (Communities)

- [Audio Source Separation community — SigSep](https://sigsep.github.io/)
  Research community maintaining benchmarks, datasets, evaluation tools, and reference implementations. Use for: checking claims about model quality against shared benchmarks.

## Gaps

- A web service's exact architecture, training set, and post-processing cannot be known unless that service publishes technical documentation.
- `Dum Dum.mp3` has no isolated ground-truth stems in this workspace, so its output can be listened to but cannot receive an honest SDR score.
