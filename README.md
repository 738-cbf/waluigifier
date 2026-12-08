# waluigifier

Experimental weight-space arithmetic for extracting the instruct delta ($\Delta W = W_{\text{instruct}} - W_{\text{base}}$) from `Llama-3.1-8B-Instruct` vs `Llama-3.1-8B` (base) and applying scaled positive/negative interventions:

$$W(\alpha) = W_{\text{base}} + \alpha (W_{\text{instruct}} - W_{\text{base}})$$

Inspired by the [Waluigi Effect](https://www.lesswrong.com/posts/D7PumeYTDPfBTp3i7/the-waluigi-effect-mega-post), Task Arithmetic (Ilharco et al., 2023), Chat Vectors (Huang et al., 2024), and Model/Logit Diff Amplification.

> Status: Planning & initial setup.
