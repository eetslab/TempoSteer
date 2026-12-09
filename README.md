# TempoSteer

**Learning to Compose Time with Lexical Direction Steering for LLM-Based Time Series Forecasting** (AAAI 2027)

[Paper on arXiv (2612.12285)](https://arxiv.org/abs/2612.12285)

TempoSteer adapts a pretrained language model for long-term time series forecasting. The **Learnable Temporal Interface (LTI)** composes temporal tokens from observations and maps the backbone outputs back to forecasts. **Temporal Lexical Direction Steering (TLDS)** uses statistics of each input series to steer its tokens along directions derived from contrastive word pairs in the pretrained embedding space.

![Overview of the TempoSteer architecture from Figure 2 of the paper](assets/temposteer-overview.png)

[Extended appendix (PDF)](docs/TempoSteer_Appendix.pdf)
