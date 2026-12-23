[README.md](https://github.com/user-attachments/files/36772336/README.md)
# Uncovering the Prior of a Bayesian Agent (G15, Level 01)

Analysis code and data for our report from Cog-SUP class "Bayesian modeling of brain and behavior" instructed by Jonathan Vacher and Jean Daunizeau. 
It estimates the prior mean and variance of an artificial observer from its two-alternative forced choices.

## Files

| File | Content |
|---|---|
| `G15_analysis.ipynb` | Full analysis, from the pilots to the figures |
| `data/G15_pilot1_results.csv` | Pilot 1 |
| `data/G15_pilot2_results.csv` | Pilot 2 |
| `data/G15_main_input.csv` | Trials uploaded to the website for the main run |
| `data/G15_main_results.csv` | Main run with the observer's answers |
| `fig1_curves.png` / `.pdf` | Figure 1: psychometric curves |
| `fig2_pse_line.png` / `.pdf` | Figure 2: PSE against probe position |
| `bmcb.py` | Earlier data-collection helper; not imported by the notebook |


## Main results

Maximum likelihood on the main run, with 95 % bootstraps intervals:

- prior mean μ₀ = −0.888 [−0.911, −0.865]
- prior variance σ₀² = 0.717 [0.687, 0.748]

## Contributors 
Bipin GC, Johanne Bohn, Alphonse Jouan, Ena Zoric
