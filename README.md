# Causal Methods for HCI: lecture notebooks

These are the lecture notebooks of CS 598, Causal Methods for HCI, taught by Hari Sundaram at the University of Illinois Urbana-Champaign (Spring 2027). Each notebook works through the computation of one lecture in Python. We state a model as formulas, write the model in [NumPyro](https://num.pyro.ai), fit the model, check the fit, and read the result as an answer to a causal question. The course follows McElreath, R. (2020). *Statistical Rethinking: A Bayesian Course with Examples in R and Stan* (2nd ed.). Chapman and Hall/CRC. https://doi.org/10.1201/9780429029608

## Why this repository exists

The course teaches one workflow for causal questions in human-computer interaction: state the estimand, draw the causal model, write a generative model, test the model on simulated data, and only then fit the real data and read the posterior. The notebooks are where the workflow becomes code. We publish the notebooks for two groups of readers. Students of the course can read and run every notebook outside PrairieLearn, in its full form. Anyone who teaches or studies Bayesian causal inference can use the notebooks as worked examples in Python: each model is given as formulas beside its code, each figure has a caption that says what to look at, and each notebook ends with a summary of its steps and its main takeaways.

## How these notebooks relate to the course's PrairieLearn workspaces

Students of the course run the notebooks in PrairieLearn workspaces, which have 1 GB of memory. Most notebooks here are the same as the ones in the workspaces. A few are fuller: where a computation needs more memory than a workspace has, the workspace's notebook runs a lighter version and says so in its first cell, and the notebook here runs the computation as on the lecture's slides. At present one notebook differs, `lecture_04b_simulation_based_calibration.ipynb`, which builds a new sampler for each of its 100 fits and needs about 3 GB of memory.

## The notebooks

| Lecture | Notebook | Title |
|---|---|---|
| 1. Introduction | [`lecture_01a_coin_toss_inference.ipynb`](lecture_01/lecture_01a_coin_toss_inference.ipynb) | Bayesian Inference: Coin Toss Example |
| 2. The garden of forking data | [`lecture_02a_globe_tossing.ipynb`](lecture_02/lecture_02a_globe_tossing.ipynb) | Globe Tossing and Bayesian Inference |
| 3. Good King Markov | [`lecture_03a_metropolis_hastings.ipynb`](lecture_03/lecture_03a_metropolis_hastings.ipynb) | The Metropolis-Hastings Algorithm |
| 3. Good King Markov | [`lecture_03b_island_hopping.ipynb`](lecture_03/lecture_03b_island_hopping.ipynb) | King Markov and the Metropolis Algorithm |
| 3. Good King Markov | [`lecture_03c_mcmc_diagnostics_numpyro.ipynb`](lecture_03/lecture_03c_mcmc_diagnostics_numpyro.ipynb) | MCMC Diagnostics for a Hierarchical Model |
| 4. Geocentric models | [`lecture_04a_bayesian_linear_regression.ipynb`](lecture_04/lecture_04a_bayesian_linear_regression.ipynb) | Bayesian Linear Regression |
| 4. Geocentric models | [`lecture_04b_simulation_based_calibration.ipynb`](lecture_04/lecture_04b_simulation_based_calibration.ipynb) | Simulation-Based Calibration |
| 5. First causal steps | [`lecture_05a_kung_height_weight.ipynb`](lecture_05/lecture_05a_kung_height_weight.ipynb) | A Linear Regression of Weight on Height for the !Kung San Adults |
| 5. First causal steps | [`lecture_05b_causal_sex_height_weight.ipynb`](lecture_05/lecture_05b_causal_sex_height_weight.ipynb) | Sex, Height and Weight: Two Causal Models Tested on Synthetic Data |
| 5. First causal steps | [`lecture_05c_total_vs_direct_effects.ipynb`](lecture_05/lecture_05c_total_vs_direct_effects.ipynb) | Sex, Height and Weight: Total and Direct Effects in the !Kung Data |
| 6. Elemental confounds | [`lecture_06a_causal_dags_intro.ipynb`](lecture_06/lecture_06a_causal_dags_intro.ipynb) | Causal DAGs and Confounding |
| 6. Elemental confounds | [`lecture_06b_waffle_divorce_confounding.ipynb`](lecture_06/lecture_06b_waffle_divorce_confounding.ipynb) | The Waffle House Paradox — Confounding in Real Data |
| 6. Elemental confounds | [`lecture_06c_pipes_colliders_descendants.ipynb`](lecture_06/lecture_06c_pipes_colliders_descendants.ipynb) | Pipes, Colliders and Descendants |

Every notebook is stored with the printed output and the figures of its run. Thus you can read a notebook without running the code. We add the notebooks of later lectures during the term.

## Running a notebook

1. Install the packages at the versions of our runs: `pip install -r requirements.txt` (Python 3.12). On a Mac with an Intel processor, install `jax`, `jaxlib` and `numpyro` from conda-forge, as the comment at the top of `requirements.txt` says.
2. Start Jupyter in the repository's top folder, open a notebook in its `lecture_NN` folder, and run all of its cells.

The notebooks use relative paths. Keep the layout of the repository:

- `lecture_NN/`: the notebooks of lecture NN.
- `cs598_stats.py`: the course's helper functions (a highest density interval, model comparison, trace plots, and a sampler that compiles once for loops of fits). Each notebook imports the file as `cs`.
- `rethinking-numpyro/data/`: the data files that the notebooks read.
- `figs/lectN/`: the diagrams that the notebooks show; a run of a notebook also saves the notebook's figures there.
- `studies/`: scripts of larger studies that a notebook reports and that take too long for a notebook. At present there is one, `sbc_coverage_1200.py`, the 1,200 simulations behind Section 5 of `lecture_04b_simulation_based_calibration.ipynb`; run the script from the `studies` folder (about 10 minutes).

With other versions of the packages the notebooks may still run, and their numbers may then differ slightly from the stored output.

## Data and credits

The data files in `rethinking-numpyro/data/` come from Du Phan's NumPyro translation of the book's code, [fehiepsi/rethinking-numpyro](https://github.com/fehiepsi/rethinking-numpyro), whose license is in that folder. The files originate in the [`rethinking`](https://github.com/rmcelreath/rethinking) R package that accompanies the book, which its author distributes under the GPL (version 3 or later). The file `Howell1.csv` is the census data from Nancy Howell's fieldwork among the Dobe !Kung: Howell, N. (1979; 2nd ed. 2000). *Demography of the Dobe !Kung*. Reissued by Routledge, 2017. https://doi.org/10.4324/9780203793480

## License

The code (the code cells of the notebooks and `cs598_stats.py`) is under the MIT License, in the file [`LICENSE`](LICENSE). The text of the notebooks, their figures and the diagrams are under the Creative Commons Attribution 4.0 International License (CC BY 4.0); the file [`LICENSE-TEXT.md`](LICENSE-TEXT.md) gives the terms and a suitable credit. The data files keep the terms of their sources, named above.
