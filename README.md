# SURB: code as run

## 1. What this repository is

- This is the code of the paper "SURB: image-evidence necessity and record-blind verification to reduce and bound shortcut uncertainty in breast ultrasound report generation", submitted to Medical Image Analysis. It holds the three components of the method, the scripts that produced each reported result, and the job scripts that launched them.
- The files are the ones that ran on our training server (snapshot of 2026-11-19), under their as-run names. A second snapshot of the same day added the job queue file, the expected values of one analysis, the package lists of the overlays and of a second interpreter, and two checksum registries (Sections 6, 8.1 and 9). Two kinds of change were made:
  1. The absolute server root became the environment variable `SURB_ROOT`. The status and result folder, which on our server lay outside the root, became `$SURB_ROOT/reveal_status`.
  2. Names of people, machines and private tools, message identifiers, and remarks about approvals were removed or replaced by neutral words. Most of these edits are in comments and docstrings. The others change:
     - one string that a script writes into an output file (`evaluation/figure_data/figx_1111.py`);
     - three progress messages and the target of a free-space check (`launchers/gcf/gen_full_smc.sh`);
     - one log-file name, now `run_train.log` (three launchers);
     - one folder name, now `ablation_inputs`, the folder of the blank frame (see Section 9);
     - one file name, now `analysis/readout_mask/rmask_make.py`;
     - one alternative of an error-masking regular expression (`common/mm_uncbirads/scripts/stage508_eval_stage499_full_test_report.py`);
     - one shell line that wrote to a log of another project, which was deleted (`site_recalibration/sc_score.sh`).

  Nothing was refactored, and nothing was re-run after the change. `docs/PROVENANCE.tsv` gives the sha256 and size of every released file from the snapshots, whether it is byte-identical to the as-run file, and the rules applied to it (Section 10). 23 files are byte-identical to the as-run files: 22 code files and `expected.json` of the post hoc comparison.
- The repository holds 214 code files (131 Python, 83 shell), one JSON file of expected values, this README and five files in `docs/`.
- Not included: data, weights, per-case outputs and manifests (Section 7). Almost nothing can be re-run without the in-house data (Section 9).
- Left out on purpose:
  - dated backups and superseded copies, except the earlier states of the generator trainer and its launcher and of two verifier files (Section 9);
  - earlier designs that the paper does not report;
  - the scheduler and its files, and the status, download, environment and migration scripts; the lines of the queue file that launched the reported runs are in `docs/QUEUE_LINES.tsv` (Section 8.1);
  - one-off server patches;
  - third-party copies: model cards, the Hulu-Med remote code, a vendored pycocoevalcap and a CPython tree;
  - the predecessor system, except the 17 files that the current code imports and three files included alone (`upstream/`).

## 2. Layout, and how the code finds its files

- Folders:

  | Folder | Contents |
  |---|---|
  | `common/` | shared modules that every component imports |
  | `verifier/` | component 1; `verifier/pre_enc_20261027/` holds earlier states of two of its files (Section 9) |
  | `necessity_training/` | component 2 |
  | `chain/` | component 3 |
  | `evaluation/` | interventions, scoring, reference_readouts, comparison, text_metrics, figure_data |
  | `baselines/` | zero_shot, fine_tuned |
  | `heldout/` | held-out read |
  | `site_recalibration/` | site recalibration |
  | `analysis/` | analyses |
  | `gcf/` | generated counterfactual negatives; analysed in the paper, not part of the method |
  | `small_network/` | small-network demonstration |
  | `upstream/` | three files of the predecessor system, each included alone |
  | `launchers/` | job scripts, grouped by component |
  | `docs/` | layout, provenance, environment and queue files |

- The code ran from one tree, and every script finds the other scripts and the data through that tree. This repository groups the files by component for reading but changes no path inside them. `docs/LAYOUT.tsv` gives, for each of the 214 code files and `expected.json`, its path below the root (two tab-separated columns: release path, as-run path; no header).
- To run anything, export the root and copy the files to their as-run places. From the top folder of this repository:

  ```
  export SURB_ROOT=/abs/path/reveal_us
  while IFS=$'\t' read -r rel asrun; do mkdir -p "$SURB_ROOT/$(dirname "$asrun")" && cp "$rel" "$SURB_ROOT/$asrun"; done < docs/LAYOUT.tsv
  ```

  This loop was written for the release and was not part of the as-run code. Copy the files; do not link them. `copula_chain.py` checks resolved paths, and several scripts locate themselves through their own path.
- `SURB_ROOT` must be exported.
  - 109 of the 131 Python files read it, written as `__import__('os').environ['SURB_ROOT']` (in six of them with double quotes).
  - 106 of them read it at import, at module level or in a default argument. Importing them fails with a `KeyError` when the variable is unset; this includes the `--selftest` modes.
  - The other three read it only when the function that holds it runs: `common/mm_uncbirads/scripts/stage508_eval_stage499_full_test_report.py`, `common/mm_uncbirads/mm_uncbirads/models/backbones/hulumed_processor_compat.py` and `analysis/posthoc_verifier_alone/b_e0357fec4439/posthoc_vc.py`.
  - The 22 byte-identical code files do not use it. The launchers use `${SURB_ROOT:?}`, which stops a launcher when the variable is unset.
- Constraints on the path:
  - It must be absolute.
  - It must contain no spaces, because the launchers use the variable unquoted.
  - It must contain neither `{` nor `}`, because `str.format` is applied to paths that start with it (`DEPLOYED_ADAPTER` in `esd_eyes.py`).
  - It must not contain the strings `test`, `heldout`, `breast`, `eval_test`, `decode_full` or `/lexfix/` in any letter case. The guard of `analysis/joint_licence/b_e70e496c24f7/copula_chain.py` refuses such paths.
  - Its last component should be `reveal_us`. Otherwise one message of `heldout/ho_score_run.sh` (as-run line 22, which splits paths on `reveal_us/`) fails when a decode is incomplete.
  - The scripts `heldout/ho_build.py` and `heldout/ho_glasses.py` replace the prefix `<root>/external_val/` by `<root>/external/breast/` in stored image paths. This assumes manifests written under the same root.
- Sub-paths the code expects below the root:
  - Code, placed by the loop above: `reveal_esd/code`, `reveal_esd/heldout`, `reveal_esd/sitecal`, `setup`, `reeval_v2_new`, `ntk_smallnet_1106/code`, `rmask`, `external_val`, and three folders below `mm_uncbirads` (`mm_uncbirads/mm_uncbirads`, `mm_uncbirads/scripts`, `mm_uncbirads/scripts_etsp`).
  - `mm_uncbirads`: code, and the working directory of most jobs. Most launchers change into it before they run Python; some change into other folders, for example `run_meteor.sh`, `abl_text_1107.sh`, `small_network/run_pm1.sh`, `run_01.sh` and `copula_job.sh`. The image paths of the manifests are relative to it, and the base models are in `checkpoints/backbones/<org>__<name>`.
  - `reveal_etsp/verbal3_manifests/{dropout,breast}` and `reveal_etsp/roi_crops/roi_index.jsonl`. The crop paths stored in the ROI index start with an absolute folder of an earlier server. `common/esd_s2.py` (line 69) and `analysis/readout_mask/rmask_make.py` (line 40) replace that prefix by `$SURB_ROOT/reveal_etsp` when they read the index; it is the only absolute path of one of our machines left in the code.
  - `lexfix/interp/<seed>_a0.5/lora_adapter`: the adapters of the baseline generator.
  - `lexfix/r3/no6/<seed>/decode_val/full_test_predictions.jsonl`: the validation references.
  - `ablation_inputs/constant_gray.jpg`: the blank frame.
  - `external/{busbra,breast,breast_raw,busi,uned}`, and `models/kandinsky22_inpaint`.
  - `reveal_esd/out/{eyes,motiv,gen,su,tfree,xf3,zs,ctx_zs,negs}`, `reveal_esd_train/<run>_<seed>` and `reveal_esd/logs`.
  - `reveal_status`: status and result files. Most of them are aggregates. Three pre-run checks also write the first characters of a few generated reports of in-house validation cases there: `launchers/baselines/zs_smoke.sh` (per model, the first 70 characters of one report and the last 26 characters of each of four reports), `launchers/necessity_training/sp_job.sh` (the first 160 characters of two decodes) and `launchers/baselines/xf2_job.sh` (the first 100 characters of two decodes). `evaluation/figure_data/figx_1111.py` writes six example cases of the public BrEaST set there.
  - `envs/reveal/bin/python` and `envs/qwen38/bin/python`: the launchers call these interpreters.
  - `pydeps` and `pydeps_gen`: package overlays put first on `PYTHONPATH` (Section 6).
  - `hf_home` and `tmp`.
- Job queue: several launchers do not start a run themselves.
  - They append a line to `setup/jobs.tsv`: priority, name, GPU memory needed in MiB, and the command with `{G}` for the GPU index, separated by tabs. Some also read `setup/jobs.done` and `setup/gpus.txt`.
  - The scheduler that consumed the queue is not released.
  - To use such a launcher, run the quoted command from `$SURB_ROOT`, with a GPU index in place of `{G}`. The commands use paths relative to the root (`bash setup/...`, `bash reveal_esd/heldout/...`).
  - The queue file, as it stood on 2026-11-19, is in the second snapshot (515 lines). `docs/QUEUE_LINES.tsv` holds its lines of the reported runs (Section 8.1). `setup/jobs.done` and `setup/gpus.txt` are not released.

## 3. The three components

1. **Record-blind verifier** (`verifier/`, `common/eyes.py`).
   - `verifier/eyes_train.py` defines and trains it (class `Glasses`). The inputs are the key frame only. The outputs are the descriptor and BI-RADS probabilities and a Gaussian size density on the recorded log area. Each head has its own temperature.
   - It was trained as five cross-fitted folds (`g_cfb0-4`).
   - `verifier/eyes_evid2.py` writes the evidence file `evid_gcfb.jsonl`. `common/eyes.py` `evid_line` turns one entry into the evidence line of the prompt.
   - The test of the recorded size is `chain/lce_pre.py` `pi_of`: a likelihood ratio against the population density, with epsilon = 0.2.
   - The lesion box comes from the ROI index of the predecessor's localization network (`common/eyes.py`). On BrEaST the lesion box given to the verifier is the bounding box of the dataset's lesion mask, not that of the localization network, and the record's size was computed from the same mask (`upstream/build_breast_manifest.py`; `heldout/ho_glasses.py` and `site_recalibration/sc_inputs.py`, through `mask_box` of `verifier/eyes_extern.py`; Section 9).
2. **Necessity training** (`necessity_training/esd_eyes.py`; engine `common/esd_sp.py`).
   - The loss is cross-entropy plus a hinge with a margin. The hinge acts on the generator's own per-token mean log-likelihood of the same report under two inputs: the patient's frame, and a size-matched real negative (function `negatives`; the hinge is in `cmd_train_eyes`).
   - The final configuration, SM, is run `d256evcf3`.
3. **Licensed reasoning chain** (`chain/`).
   - `esd_lce.py` has three steps. Look writes the findings without the record. Verify calls `lce_pre.pi_of`. In Conclude, only the licensed size and the verdict enter.
   - `esd_lc.py` holds the measured size (`Geo`) and the six-class readout. `Geo` reads lesion boxes only from the ROI index. Whether that index holds boxes for the BrEaST frames cannot be seen from the released code.
   - `lce_score.py` is the Decide step. It applies an image prior with beta = 0.5, and the decision is taken inside the image-only ordinal conformal set of `eyes_guard.py` at alpha = 0.1.
   - The quality-gate statistics are in `evaluation/scoring/rb_extra.py` and `fig_data2.py`.
   - No released script writes the final report and category for a new case. The prior, the conformal set and the decision are applied only inside scorers and analyses (`chain/lce_score.py`, `evaluation/scoring/rb_metrics.py`, `evaluation/scoring/fig_data2.py`, `chain/lce_pre.py`, `analysis/posthoc_verifier_alone/b_e0357fec4439/posthoc_vc.py`), on rows that have a reference category.

## 4. Internal names

- **Project and folder names.** `REVEAL`, `REVEAL-US`, `reveal_us` and `reveal_esd` are project and folder names. `Vouch` is a former working name of SURB (one docstring). `REVEAL_BASE` is the environment variable for the Hulu-Med-14B folder.
- **Verifier names.** `eyes` and `glasses` mean the verifier and its image-side code.
  - `g_cfb0-4`: the five cross-fitted folds, trained with BUS-BRA and BUSI rows.
  - `gbb`: the same recipe without folds.
  - `evid_gcfb.jsonl`: the evidence lines.
  - `evid_rel720.jsonl`: an earlier evidence file from linear heads; it is the source of the blank-frame entry.
- **Generator names.**
  - `esd_*`: generator-side modules (the prefix comes from an earlier design).
  - `deployed`, `lexfix`: the baseline generator and its adapter folder.
  - `cf`, `EYES_CF`: the necessity hinge.
  - SM: size-matched negatives.
- **Run names.**
  - `d256`: one more epoch. `d256cf`: necessity only. `d256ev3`: evidence line only. `d256evcf3`: SM, the final generator.
  - `d256evcf3r`: random negatives. `d256evcf3nb`: no category in the evidence line.
  - `d256evcf3m005`, `m2`, `w05`, `w2`: margin 0.05 or 0.2; weight 0.5 or 2.
  - `d256sa`, `d256ev3sa`: swapped-record augmentation, without or with the evidence line.
  - `d256evcf3blank`, `cor`, `bn`, `bnv`: blank-frame, cropped and noised-lesion negatives.
  - `d256evcf3l1`, `l4`: the LSE form with K = 1 or 4.
  - `d256evcf3bal`, `dir`: SM-bal and SM-dir.
  - `d256evcf3ga_`, `gat_`, `gab_`, `balgab_`, `dirgab_smcfull_proj`: SM+GCF, +GCF_sent, +GCF_dir, SM-bal+GCF_dir and SM-dir+GCF_dir.
  - `d256evcf3su`, `sushuf`: SU weighting and its control.
  - `d256perm` and `sp14perm`, with the controls `d256` and `sp14`: the predictivity intervention.
  - `lce`: the licensed chain.
  - `q35`, `xf38`, `hmf`: fine-tuned Qwen3.5-9B, Qwen3.8-27B and Hulu-Med-Flash-27B.
  - `zs_<model>_s0`: zero-shot.
  - Seeds `s42`, `s1337`, `s2024`; repeats `s7`, `s99`, `s314`.
- **Cells** (`motiv` = record interventions).
  - `none`: own record. `swap`: another patient's record. `nometa`: no record. `metaonly`: own record with a blank frame.
  - `imgswap`, `imgswapA`: another frame. `f_size`: size only, from the donor.
  - `sc050` ... `sc200`: size scaled. `agep20`, `agem20`: age plus or minus 20.
  - Reading-line cells: `noauto`, `recordonly`, `blanknometa`.
  - Evidence-line cells: `blankmean`, `blanknoev`, `blankownev`, `evswap`, `pixswap`.
  - `rm_*`: read-outs masked.
- **Other terms.**
  - Reading line: the line that starts with `影像自动读片`, which the baseline system writes into every prompt.
  - `guard`, `guardrail`: the image-only ordinal conformal set. `CCD`, `fuse=`: the image prior.
  - `IGCA`: the report-level comparator. `condprobe`: the reference readouts. `tfree`: the matched-specificity readout.
  - `copula_1108`: the joint licence. `posthoc_1116`: the verifier-alone comparison.
  - `ho`: held-out. `primary`: the 369-report test subset. `sc_`: site recalibration. `rb_`: robustness scorers.
  - `stage 4`: training with generated negatives. `smcfull`: the production sampler run. `proj`: projection selection.
  - `b_<id>` and `g_<id>`: build identifiers of dated analyses. The folder names and the output names carry them.
  - `a800`: a dictionary key in `evaluation/scoring/motiv_analyze.py` that labels the decode made on the earlier server (the reference for decoding noise). The script prints it; it was kept because it is a functional key.
- **Comment labels.** Comments also carry working labels, such as innovation 1/2/3, rung 3/4, D0-D2, definition 32 and propositions 34-38 of an internal theory note, and the names of internal pre-registration notes. Dated notes in comments (for example "draft 11-06, approved 11-07") were kept as they ran.

> **To be filled by the authors before publication:** table mapping the working labels to the paper's labels.
>
> | Working label in the code | Label in the paper |
> |---|---|
> | innovation 1 / 2 / 3 | |
> | rung 3 / rung 4 | |
> | D0, D1, D2 | |
> | definition 32 | |
> | propositions 34-38 | |

## 5. From the paper to the code

Each entry gives the paper item, the files, the launcher or invocation, and the aggregate file (where there is one).

- **Sec. 3.2.2 and Supp. S6.2, interventions.**
  - Files: `evaluation/interventions/*`, and `heldout/ho_build.py` (`--split val --check` rebuilds all 13 cells).
  - Launcher: `launchers/evaluation/motiv_nometa.sh`.
  - Not covered by any released builder:
    - the reading-line cells `val_noauto.jsonl` (own frame and record, no reading line), `val_recordonly.jsonl` (blank frame and own record, no reading line) and `val_blanknometa.jsonl` (blank frame and own reading line, no record); the definitions are in `launchers/evaluation/auto_job.sh`, lines 2-4. They feed the reference readouts, the predictivity bootstrap (`evaluation/scoring/auto_boot.py`) and `run_cond4.sh`, `dline_job.sh` and `auto_job.sh`. No builder of these files is in the snapshot;
    - the cell `meas`, one of the two default cells of `launchers/evaluation/motiv_cond.sh` (`meas ownsize`). Its builder `setup/build_meas.py` is in the snapshot but not released. `ownsize` is one of the 13 cells of `heldout/ho_build.py`.
- **Sec. 3.2.2, Supp. S6.3 and Table 2, reference readouts.**
  - Files: `evaluation/reference_readouts/*`, `verifier/eyes_probe.py`.
  - Launchers: `run_cond4.sh`, `eyes_probe_job.sh`. `eyes_condprobe5.py` has no launcher.
  - Output: `eyes_cond4.txt` (written by `run_cond4.sh`) and `eyes_cond5.txt` (standard output of `eyes_condprobe5.py`, saved by hand).
- **Sec. 4.2, Fig. 4 and Supp. S6.4, S6.13, the shortcut in the baseline generator.**
  - Files: `evaluation/scoring/fig_data2.py`, `common/esd_lib.py`, `common/esd_gpu.py`, `evaluation/figure_data/figx_1111.py`.
  - Launchers: `motiv_more3.sh`, `motiv_nometa.sh`, `motiv_fields.sh`, `motiv_cond.sh`, `imgA_job.sh`, `dline_job.sh`.
  - Output: `fig_data2.json`.
- **Supp. S6.4, read-outs masked.**
  - Files: `analysis/readout_mask/*`, `launchers/analysis/rmask_job.sh`, `motiv_cond.sh`, `evaluation/scoring/motiv_table.py`.
  - There is no stored output, and the cell files have no builder in this release.
- **Sec. 4.2 causes, Fig. 5 and Supp. S6.5, S6.7, S6.8.**
  - Files: `necessity_training/esd_eyes.py` (`EYES_SIZEPERM`), `analysis/label_audit.py`, `evaluation/scoring/auto_boot.py`.
  - Launchers: `cause_job.sh`, `auto_job.sh`, `run_autoboot.sh`, `sp_job.sh`. The 20-year age shift of `d256perm`, `sp14perm` and `sp14` was decoded through a wrapper of `eyes_job.sh` that is not released (Sections 8 and 8.1).
  - Output: `eyes_autoboot_d256.txt`.
  - Pretraining prior: `analysis/pretraining_prior/*`, launched by `ctx_zs_job.sh`.
- **Supp. S6.10, encoders.**
  - Files: `verifier/eyes_train.py --encoder`, `eyes_extern.py`, `eyes_extern_cmp.py`.
  - Launchers: `enc_cmp_job.sh`, `enc_cmp.sh`, `eyes_glasses_job.sh`. The reference recipe is in `busi_smoke.sh` and `beam_job.sh`.
  - Output: `eyes_enc.txt`, `eyes_glasses.txt`.
- **Supp. S6.12, Table S6.2 and Figs. S6.1-S6.4, small network.** Files: `small_network/*` (the figure builders are not released).
- **Sec. 3.4 and Supp. S2.1, S7.1, verifier.**
  - Files: `verifier/eyes_train.py`, `eyes_evid2.py`, `eyes_evid.py`, `common/eyes.py`; earlier states in `verifier/pre_enc_20261027/` (Section 9).
  - Launchers: `eyes_glasses_job.sh`, `busi_smoke.sh`, `evid3_chain.sh`.
- **Supp. S2, lesion-localization network.**
  - Files: `upstream/roi_crops.py` and `common/mm_uncbirads/mm_uncbirads/models/mask_decoders.py`.
  - These cover inference only; the training code is not in this release.
- **Sec. 3.5, Table 1 and Supp. S2.3, S7.2-S7.4, necessity training and negatives.**
  - Files: `necessity_training/esd_eyes.py`, `analysis/neg_audit.py`.
  - Launcher: `eyes_job.sh`; its state of 2026-10-22 is `launchers/necessity_training/eyes_job_pre_sa_20261022.sh` (Section 9).
- **Sec. 3.6 and Supp. S2.4, S7.6, chain.** Files: `chain/*`. Launcher: `lce_job.sh`.
- **Sec. 4.3, Table 3 and Supp. S8.9, S4 (Tables S4.1-S4.2), held-out read.**
  - Files: `heldout/*`.
  - Launchers: `ho_glasses.sh`, `ho_dep.sh`, `ho_eyes.sh`, `ho_lce.sh`, `ho_score_run.sh`.
  - The BrEaST reference categories were written after unsealing, by `heldout/ho_breast_lab.py` and `ho_breast_score.sh`.
  - Output: `heldout_<set>_*.txt`, `heldout_<set>_fig_data2.json`.
- **Supp. S4, site recalibration.**
  - Files: `site_recalibration/*`. Launcher: `sc_score.sh`.
  - Output: `sitecal_recal.txt`, `sitecal_breast_dev.json`.
- **Sec. 4.3, Fig. 6, Table 4 and Supp. S8.10, S5 (Tables S5.1-S5.7), comparison and report quality.**
  - Files: `baselines/*`, `evaluation/comparison/*`, `evaluation/text_metrics/meteor_1111.py`.
  - Launchers: `zs_smoke.sh`, `zs_gate.sh`, `zs_job.sh`, `xf3_job.sh`, `xf2_job.sh`, `score_depgen.sh`, `score_ft_wait.sh`, `zs_pair.sh`, `run_meteor.sh`.
  - Output: `zs_score_<split>.json`, `zs_pair.txt`.
- **Table S5.8, chain descriptor F1.** File: `heldout/fig_data2_ho.py`.
- **Table S8.5 and Sec. 4.3, verifier alone (post hoc).** Files: `analysis/posthoc_verifier_alone/*`, with `expected.json`, the expected values that `posthoc_vc.py` reproduces before it prints a result (Section 9).
- **Sec. 4.4, Tables 5 and 6, Fig. 7 and Supp. S8.11, Table S3.8.**
  - Files: `evaluation/scoring/rb_ablate.py`, `fig_data2.py`, `eyes_sensspec.py`, `evaluation/text_metrics/abl_text_1107.py`, `meteor_abl_1111.py`.
  - Launchers: `ss_job.sh`, `abl_text_1107.sh`.
  - Output: `eyes_ss2-4.txt`, `abl_text_1107.tsv`.
  - Table 7 compiles other tables.
- **Table S8.2, matched specificity.** Files: `analysis/validation_additions_1114/g_01a726719356` and `g_ba45e7254b54`.
- **Table S8.3, corrupted negatives.** `analysis/validation_additions_1114/b_f9e9d92e694e/add1114_cpu.sh`, with `rb_ablate.py` and `eyes_sensspec.py`.
- **Sec. 4.5.1 and Supp. S8.12, channels.**
  - Files: `evaluation/interventions/mk_r3cells.py`, `mk_imgswapA.py`.
  - Launchers: `rung3_job.sh`, `imgA_job.sh`.
- **Sec. 4.5.2 and Supp. S3 (Tables S3.1-S3.7), S8.13, S8.15: margin, weight, K, balancing, GCF variants, repeats and permutation tests.**
  - Files: `necessity_training/esd_eyes.py`, `evaluation/scoring/eyes_stage4_boot.py`, `eyes_seedperm.py`, `eyes_s4_diag.py`, `gcf/genvar_dry.py`.
  - Launchers: `eyes_job.sh`, `genvar_job.sh` (SM+GCF_sent and SM+GCF_dir), `rep_chain.sh`, `balgab_smoke.sh`, `genadd_chain.sh`, `genvar_smoke.sh`, `gen_stage4_post_*.sh`.
  - Output: `eyes_s4_rep.txt`, `eyes_s4_1105.txt`, `eyes_s4_1105b.txt`, `eyes_s4_genvar.txt`.
- **Supp. S1 (Table S1.1) and Fig. 3b, construction of the generated negatives.**
  - Files: `gcf/*`. In `gen_gates.py`, `Measurer` is the network that re-measures the generated frames.
  - Launchers: `launchers/gcf/*`.
- **Sec. 4.5.2 and Supp. S8.14, Table S8.4, shortcut uncertainty.**
  - Files: `analysis/shortcut_uncertainty/*`, and the `su_*` functions in `esd_eyes.py`.
  - Launchers: `su_smoke_job.sh`, `suval_job.sh`, `su_post.sh`.
  - Output: `eyes_su_1107.txt`.
- **Supp. S8.3, IGCA comparator.** `chain/lce_pre.py` main, `chain/lce_score.py`.
- **Supp. S8.7, confidence gate.**
  - Files: `analysis/confidence_gate/ef_eval.py`, `common/esd_ef.py`.
  - Launchers: `ef_job.sh`, `eval_ef.sh`. In the queue file, the evidence-first runs of the earlier system were started through six launchers that are not released (Section 8.1). One of them wraps `ef_job.sh`. Four run `common/esd_ef.py` directly, three of them followed by `ef_eval.py`. One trains and scores a variant model with scripts that are not released.
- **Sec. 4.6.1, Fig. 8 and Supp. S8.16, verifier on validation.** Files: `eyes_condprobe4.py`, `eyes_condprobe5.py`, `evaluation/comparison/ref_img.py`, `fig_data2.py`.
- **Sec. 4.6.2, Table S8.1 and Supp. S8.4, App. A.7, chain on validation.**
  - Files: `chain/lce_score.py`, `evaluation/scoring/rb_metrics.py`, `rb_extra.py`, `fig_data2.py`.
  - Launcher: `lce_job.sh`.
  - The invocation with the prior is recorded in `heldout/ho_score_check.sh`, line 24.
- **Sec. 4.6.2 and Supp. S2.5, Tables S2.1-S2.2, joint licence.** Files: `analysis/joint_licence/*`.
- **Items with no script of their own:**
  - Supp. S6.6, S6.9, S6.11 and Table A.1;
  - the Clopper-Pearson limits, computed by a helper on the manuscript side;
  - all figure and table builders.

  These builders read the aggregate files written by the released scorers: `fig_data2.json`, `heldout_*_fig_data2.json`, `zs_score_<split>.json`, `zs_pair_<split>.json`, `abl_text_1107.tsv`, the `figx_1111` grids, and the `tfree` and `posthoc` result files. They are not part of this release.
- **Baseline generator.** The recipe is in `common/esd_sp.py`. The adapters `lexfix/interp/<seed>_a0.5`, a 1:1 weight average of two adapters of the predecessor system, were not produced by code in this release.
- **Superseded files the paper's sources cite.**
  - `eyes_condprobe2.py` and `eyes_condprobe3.py` are not released. The cost and score definitions they are cited for are in `evaluation/reference_readouts/eyes_condprobe4.py`: a `class_weight` balanced fit with the decision by least expected quadratic cost, and an unweighted fit for the log-loss. The donors of the reference's image swap are those of `val_imgswap` (`eyes_condprobe4.py`).
  - A one-off server patch set the semantics of the repeats. Its effect is in the released files: in `cmd_train_eyes` of `necessity_training/esd_eyes.py`, `EYES_INIT_SEED` chooses the baseline adapter to continue from, and `--seed` keeps the randomness. `eyes_score.py` and `eyes_stage4_boot.py` fall back to the references of `s42`.
- **Files named in comments but not released.** Comments and docstrings of released files mention these files, which are not in this release:
  - the scheduler `setup/sched2.sh` and its queue (Section 2);
  - one-off server patches: `patch_su.py`, `patch_genvar.py`, `patch_rescore.sh`, `patch_rescore_1107.sh`;
  - earlier, superseded or predecessor scripts: `motiv_run.sh`, `gen_full.sh`, `boot2_job.sh`, `eyes_fuse.py`, `eyes_igca.py`, `eyes_pair_boot.py`, `eyes_condprobe3.py`, `neg_tables_v1_20261030.py`, `bch_fit.py`, `esd_eval2.py`, `esd_final.py`, `decode_shard_no6.py`, and `jointcp.py` (folded into `copula_chain.py`);
  - a table tool on the manuscript side, `make_compare_table.py`;
  - third-party code: the Hulu-Med model code shipped with its checkpoint (`configuration_hulumed_*.py`, `modeling_hulumed_*.py`, `processing_hulumed.py`, `image_processing_hulumed.py`) and the mDPO file `modeling_bunny_phi.py`.
- **Line numbers.** The paper's internal source notes cite line numbers of the 2026-11-05 state of the files. Use the function names to find the same places in the released files.

## 6. Environment

All versions below were read on the server on 2026-11-19, after the runs, in two captures. The snapshots do not show whether they changed between the runs and that day.

- **Main interpreter** (`envs/reveal`): Python 3.12.3.
  - Main packages: torch 2.5.1+cu124 (CUDA 12.4), transformers 5.9.0, peft 0.19.1, bitsandbytes 0.49.2, accelerate 1.13.0, safetensors 0.7.0, scikit-learn 1.8.0, scipy 1.17.1, pillow 11.0.0, opencv-python 4.13.0.92 and qwen-vl-utils 0.0.14.
  - The full list is in `docs/environment_pip_freeze.txt`. It also lists packages that the setup scripts did not install, for example jupyterlab and nuscenes-devkit.
  - Hardware and system: NVIDIA A100-SXM4-80GB, driver 580.196.07; Red Hat Enterprise Linux 9.8.
- **Overlays.** The launchers put package folders below the root first on `PYTHONPATH`:
  - `pydeps`: its only package metadata is `numpy-2.1.3.dist-info`. With `pydeps` first on `PYTHONPATH`, as the launchers set it, the interpreter imported numpy 2.1.3 in the capture of 2026-11-19; its own pip freeze lists numpy 1.26.4.
  - `pydeps_gen`, ahead of `pydeps` for the generated negatives (`launchers/gcf/gen_job.sh`): its only package metadata is `diffusers-0.40.0.dist-info`. bitsandbytes AdamW8bit is optional.
- **Second interpreter** (`envs/qwen38`), for the fine-tuned comparison models (`esd_xf2.py`, `esd_xf3.py`, including Hulu-Med-Flash-27B), the zero-shot runs (`zs_gen.py`) and `ctx_zs.py` with qwen38: Python 3.12.3.
  - Main packages: torch 2.8.0+cu126, torchvision 0.23.0+cu126, transformers 5.19.0, peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2, safetensors 0.8.0, tokenizers 0.23.3, huggingface_hub 2.2.0, numpy 2.5.4 and pillow 12.3.0.
  - The full list is in `docs/environment_second_interpreter_pip_freeze.txt`.
  - The launchers run it with `PYTHONPATH` unset (`envq` in `xf2_job.sh`, `xf3_job.sh` and `zs_job.sh`; `envb` in `ctx_zs_job.sh`), so no overlay applies to it.
- **METEOR:** pycocoevalcap, installed unpinned by `run_meteor.sh` into `./vendor`; the package metadata there is version 1.2. It runs its `meteor-1.5.jar` with Java, OpenJDK 17.0.21.
- **Read-out mask:** `rapidocr_onnxruntime` 1.4.4, with onnxruntime 1.31.0, opencv_python_headless 5.0.0.93, pyclipper 1.4.0, pyyaml 6.0.3, shapely 2.2.0, six 1.17.0 and tqdm 4.70.1. These are the package metadata of a third folder below the root, `ocrdeps`. No file of the code snapshot names that folder, so how the read-out-mask runs put it on the path is not recorded.
- **Offline loading:** every launcher that sets `CUDA_VISIBLE_DEVICES` to a GPU index held in a variable also sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and unsets `HF_TOKEN` (read from the launchers). The small-network launchers `run_pm1.sh` and `run_01.sh` use GPU 0 and set none of them; their script, `ntk_shortcut.py`, loads no pretrained model (read from the code). Several CPU-only launchers set none of them either. `run_meteor.sh` runs `pip install` of pycocoevalcap, with no offline setting, when the METEOR jar is missing (line 7). Loading Hulu-Med executes the model code shipped in its checkpoint folder, and several loaders use `torch.load` with pickle.

## 7. Data and models

- **Not released:**
  - the in-house hospital frames, records and reports;
  - manifests and the ROI index;
  - the verifier outputs and evidence files;
  - generated images, which contain the original frame outside the repainted region;
  - decodes and run folders;
  - the trained weights of the verifier, the generators, the chain, the localization network and the image generator.
- **Public datasets (named, not redistributed):**
  - BrEaST-Lesions-USG (TCIA, DOI 10.7937/9WKK-Q141, CC BY 4.0; files of 15 Dec 2023) is the external set. It is split into a development half and a sealed half by the parity of the sha256 of the patient id.
  - BUS-BRA (Zenodo record 8231412, CC BY 4.0) gives extra training rows of the verifier and of the image generator.
  - BUSI (Data in Brief, 2020, CC BY 4.0), with the UNED descriptor table (doi:10.21950/Z5QHRN, CC0), also gives extra training rows of the verifier and of the image generator. Our copy of BUSI came from a third-party mirror on the Hugging Face Hub.
- **Base models (public, not redistributed).** The licences below are the licence fields of the model cards that were downloaded with the weights (for SigLIP2, the comment of our download script). They were not re-checked at the source for this release.
  - ZJU-AI4H/Hulu-Med-14B (Apache-2.0): revision b30d9161b8c23a79e20e1eca3891f63697531904, pinned in our download script (not released). A second setup script (not released) downloaded the model at the hub's then-current commit into another folder. The code loads `mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B`, and the snapshot does not record which download filled that folder.
  - Comparison models, with the revisions pinned by our download script (not released):

    | Model | Revision | Licence |
    |---|---|---|
    | Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a | Apache-2.0 |
    | lingshu-medical-mllm/Lingshu-I-8B | b004bfc0554d90bd44baedf4de08c361e71ef017 | MIT |
    | OpenGVLab/InternVL3_5-8B-HF | 741a7d03020411e666c6109218ab71e08151ef86 | Apache-2.0 |
    | FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL | 451ac32400e36cfd07b41b62cbe63e6894895b38 | Apache-2.0 |
    | ZJU-AI4H/Hulu-Med-Flash-Preview-27B | 7c6e08c6600bbb240824bf10fd72ee1957fbbecb | Apache-2.0 |
    | Qwen/Qwen3.8-27B | downloaded without a pinned revision | Apache-2.0 |

  - SigLIP2 encoders, with the revisions pinned by our download script (not released); Apache-2.0:

    | Model | Revision |
    |---|---|
    | google/siglip2-base-patch16-384 | f775b65a79762255128c981547af89addcfe0f88 |
    | google/siglip2-so400m-patch16-384 | dd658faac399427308559e2c3ac1e99cbe43845d |
    | google/siglip2-giant-opt-patch16-384 | a713301b217d38485fb2204c808367d10bc3cc40 |

  - Four further encoders of the encoder comparison (tags of `launchers/verifier/enc_cmp.sh`). The `SPEC` strings are those of the queue lines (Section 8.1), with `<models>` = `$SURB_ROOT/mm_uncbirads/checkpoints/backbones`:

    | Tag | Encoder | Queue lines and `SPEC` | What the snapshot records |
    |---|---|---|---|
    | `internvit` | vision tower of InternVL3.5 (docstring of `verifier/eyes_train.py`) | 354, 358: `hf_vit:<models>/OpenGVLab__InternVL3_5-8B-HF` | the model folder of OpenGVLab/InternVL3_5-8B-HF (table above) |
    | `lingshu` | vision tower of Lingshu-I | 355, 359: `hf_vit:<models>/lingshu-medical-mllm__Lingshu-I-8B` | the model folder of lingshu-medical-mllm/Lingshu-I-8B (table above) |
    | `usfmae` | USF-MAE | 356: `vitck:mae:<models>/usf_mae/USF-MAE_full_pretrain_43dataset_100epochs.pt` | source, revision and licence are not recorded |
    | `usfm` | USFM | 357, 360: `vitck:beit:<models>/usfm/USFM_latest.pth` | source, revision and licence are not recorded |

    A CPU check script (`setup/enc_cpucheck.sh`, not released) names the same two checkpoint files. Verifiers trained with the Lingshu, InternViT and SigLIP2-so400m encoders are the default guide readers of the image generator (`gcf/gen_smc.py`, `--guide enc_lingshu,enc_internvit,enc_sl2so`).
  - kandinsky-community/kandinsky-2-2-decoder-inpaint (Apache-2.0).
- **Expected formats:**
  - **Manifests** `{train,val,test}.jsonl` have the fields `sample_id`, `patient_id`, `image_path`, `input_prompt` and `reference_report`. `input_prompt` holds the instruction, the record segment after `可用临床元数据：` and the reading line.
  - **ROI index:** `image_path`, `box`, `empty`, `crops`.
  - **Verifier run folder** `glasses_<tag>/`:
    - `{val,hold,trainfold}_probs.jsonl`, with `sid`, `pid`, `probs` per head, `size_mu` and `size_sd`;
    - `glasses_full.pt` and `metrics.json`.
  - **Evidence file:** `img`, `split`, `p` (seven descriptor values) and `bi` (six categories). One line has a blank `split`.
  - **Condition files** `val_<cell>.jsonl`: `sample_id`, `patient_id`, `image_path`, `prompt`, `reference_report`.
  - **Run folder** `reveal_esd_train/<run>_<seed>/`:
    - `lora_adapter`, `run_config.json`, `train_log.jsonl` and `eval*/gen_<cell>.jsonl`;
    - for the chain, also `eval*/tf_none/<sample_id>.pt`, with `q6`, `lic`, `pi`, `verdict` and `meas`.
  - **Generated-negative folders** `samples_<tag>/`: manifest, probs, gates, pairs and `evid_gen`.
  - **Status and result files:** in `reveal_status` (Section 2).

## 8. How each run was launched

Several runs were started through the job queue (Section 2). `docs/QUEUE_LINES.tsv` holds the released lines of the queue file (Section 8.1). "Lines N-M" below are positions in the as-run queue file, the first column of `docs/QUEUE_LINES.tsv`. Where a run has no line in the queue file, the entry says "not in the queue file".

**Generator arms.** `bash setup/eyes_job.sh M SEED GPU`.

- Common to all `d256*` arms: `EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS=`.
- With `EYES_INIT=deployed`, the trainer continues the baseline adapter of the seed for one epoch with `--lr 5e-5` (gradient accumulation 8).
- After training, `esd_eyes.py gen` decodes the validation cells `none`, `nometa`, `metaonly`, `imgswap` and `swap`, and `eyes_score.py` scores them.

Settings per arm, and the queue lines of its runs at the seeds `s42`, `s1337` and `s2024`:

| Arm | Settings | Queue lines |
|---|---|---|
| `d256` | `EYES_INIT=deployed` | 131, 212-213 |
| `d256cf` | as `d256`, plus `EYES_CF=0.5,0.1,1.0` | 129, 214-215 |
| `d256ev3` | `EYES_INIT=deployed EYES_EVID=reveal_esd/out/eyes/evid_gcfb.jsonl` | 206-208 |
| `d256evcf3` (SM) | `EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=evid_gcfb.jsonl` | 203-205 |
| `r` | SM plus `EYES_CFNEG=random` | 209-211 |
| `nb` | SM plus `EYES_EVID_NOBI=1` | 216-218 |
| `w2`, `m2`, `w05`, `m005` | `EYES_CF=0.5,0.1,2.0` / `0.5,0.2,1.0` / `0.5,0.1,0.5` / `0.5,0.05,1.0` | 219-222, 232-240 |
| `d256ev3sa` | evidence line plus `EYES_SWAPAUG=0.5`, no hinge | 241-243 |
| `d256sa` | `EYES_SWAPAUG=0.5` | 244-246 |
| `bal`, `dir` | SM plus `EYES_CFBAL=bh` / `dir` | 376, 452, 454, 466-467 / 379, 453, 455, 468-470 |
| `blank`, `cor`, `bn` | SM plus `EYES_CFNEG=blank` / `corrupt` / `boxnoise` with `EYES_NOISE_T=500` | 380, 421, 431 / 392, 422, 432 / 423, 427, 429 |
| `bnv` | as `bn`, plus `EYES_NOISE_SCHED=vcd` | 428, 430, 433 |
| `l1`, `l4` | SM plus `EYES_CFFORM=lse EYES_CFK=1` / `4`, with `EYES_CFTAU=0.05` | 390, 413-414 / 391, 411-412 |
| `ga_smcfull_proj` | SM plus `EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_GENADD=1 EYES_GENPAIRS=out/gen/samples_smcfull/pairs_proj.jsonl EYES_EVID_GEN=.../evid_gen_sel.jsonl EYES_GENFRAC=` | 440-442 |
| `gat` | `ga_` plus `EYES_GENTOK=desc` | 460-462, through `genvar_job.sh` |
| `gab` | `ga_` plus `EYES_GENBAL=dir` | 463-465, through `genvar_job.sh` |
| `balgab`, `dirgab` | `gab` plus `EYES_CFBAL=bh` / `dir` | 472-474 / 477-479 |
| `su`, `sushuf` | SM plus `EYES_SU=b` / `shuf`, with `EYES_SU_DONORS` 2, `WIN` 256, `WARM` 32, `CLIP` 3, `MIX` 1 | 481, 483, 485 / 482, 484, 486 |
| `d256perm` | `EYES_INIT=deployed EYES_SIZEPERM=perm` | 375, 381-382, through `cause_job.sh` |
| `sp14perm` | `EYES_SIZEPERM=perm` with a fresh adapter; for its control `sp14` see below the table | 374, 385, 387, through `cause_job.sh`; `sp14`: 40 (`sp_job.sh`), 377, 386, 388 (`cause_job.sh`) |

Seeds, repeats and the other queue lines of the arms:

- Seeds: `s42`, `s1337`, `s2024`. Some runs were queued again under a new job name (for example lines 236 and 466-470); the queue file does not show which attempt produced the kept output.
- Repeats `s7`, `s99`, `s314`: `EYES_INIT_SEED=s42`, `s1337`, `s2024`. SM, `w2` and SM+GCF: lines 443-451. SM-bal and SM-dir: lines 456-459 (`s7`, `s99`) and 475-476 (`s314`).
- `gat` and `gab` were queued through `launchers/necessity_training/genvar_job.sh`, not `eyes_job.sh`. The guard runs a 24-sample smoke of the arm once, writes a pass or fail marker, and on a pass runs `eyes_job.sh M SEED GPU`. The released `genvar_smoke.sh` writes `eyes_job.sh` lines under the same job names and skips names that are already in the queue; the queue file holds the `genvar_job.sh` lines and no line that runs `genvar_smoke.sh`.
- Further validation cells of trained arms: `EYES_CONDS="f_size sc050 sc200 agep20 agem20" EYES_TAG=_cond bash setup/eyes_job.sh M SEED GPU` (lines 247-279 and 284), and for SM with `sc080` and `sc125` added (lines 223-225). With `EYES_TAG` set the launcher does not train.
- `cause_job.sh M SEED GPU` runs `eyes_job.sh M SEED GPU`, then the cells `none f_size` as a tagged extra run (lines 374-375, 377-378 and 381-388, for `sp14perm`, `d256perm`, `sp14` and `d256`).
- The control `sp14`, which the paper reports at three repeats, read from the code:
  - At `s42` it is the adapter that `sp_job.sh` trained (line 40; `sp_job.sh` fixes the seed to `s42`). It trains into `reveal_esd_train/sp14_s42` without checking for an existing adapter (line 21), and that is the run folder that `eyes_job.sh sp14 s42` reads. The queue file does not show the order in which line 40 and lines 120 and 377 ran.
  - At `s1337` and `s2024` it is the adapter that `eyes_job.sh sp14` trained, through `cause_job.sh` (lines 386 and 388), if the run folder held no adapter: `eyes_job.sh` trains when it finds none (lines 74-77). That training is a fresh adapter with `EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS=`, no `EYES_INIT` and no hinge, which the docstring of `cmd_train_eyes` calls `esd_sp` training. Whether an adapter already existed is not recorded.
  - No other line of the queue file trains `sp14` at `s1337` or `s2024`; `auto_job.sh` (lines 407-408) never trains.
  - The header comment of `eyes_job.sh` (line 4) says that `sp14` is decoded without training; the code trains when the run folder has no adapter.
- Released scripts that write queue lines, and the lines whose job name and command they write: `evid3_chain.sh` 203-206; `busi_smoke.sh` 185-190; `genadd_chain.sh` 440-442; `rep_chain.sh` 443-451; `balgab_smoke.sh` 472-476 (it writes priority 1 for 475-476, which have priority 2 in the queue file); `su_smoke_job.sh` 481-492; `su_post.sh` 493-498; `zs_gate.sh` 342-353; `gen_v3_chain.sh` 426; the two `tfree_smoke.sh` 500-508 and 510-515; `gen_full_post_smcfull.sh` 434-439 (generated-negative arms that the paper does not report; these lines are not released). No released script writes the other released lines.

The trainer of the three SM adapters of the main results is described in Section 9.

**Verifier.** `eyes_glasses_job.sh TAG GPU flags` runs `eyes_train.py`.

- Recipe (`busi_smoke.sh`): `--views frame,fovea,acoustic --rel 1 --lex 1 --la 1 --busbra 1 --busi 1`.
- Defaults: `frame_max 720`, `fixar 1`, `unfreeze 6`, `epochs 6`, `bs 8`, `lr_enc 2e-5`, `lr_head 1e-3`.
- The five folds: lines 193-197, `eyes_glasses_job.sh g_cfbK {G}` with the recipe and `--fold K --nfold 5`.
- The same recipe without folds, `gbb`, the Hulu-Med reference of the encoder comparison: lines 185, 187 and 189 (`beam_job.sh gbb`, `gbb_s1337` and `gbb_s2024`, the last two with `--seed`).
- Evidence file: `eyes_evid2.py --prefix g_cfb --out evid_gcfb.jsonl`, run by `evid3_chain.sh`.
- Blank entry: `eyes_evid.py --set rel720`. Its launcher is not released.
- Encoder comparison: `enc_cmp_job.sh TAG SPEC GPU` (lines 354-360 and 371-373), which ends with `enc_cmp.sh`. The `SPEC` strings are in Section 7; for SigLIP2 they are `siglip:<models>/google__siglip2-<size>-patch16-384` with the tags `sl2b`, `sl2so` and `sl2g` (sizes base, so400m and giant-opt; lines 371-373).

**Chain.** `lce_job.sh lce SEED GPU` (lines 226-228) runs:

- `esd_lce.py train --p_err 0.2 --cf 0.5 0.1 1.0`, with the defaults lr 5e-5, 1 epoch, gradient accumulation 8, `p_swap 0.4` and `p_none 0.1`;
- `gen` on `val_none` and `val_metaonly`;
- `tf` with `--conds swap,f_size,sc050,sc080,sc125,sc200,agep20,agem20`, and with `--image_cond blank`;
- for `s42` only, a `tf_ref` pass: `tf` with `--find_src ref` on `swap`;
- scoring of its own seed by `lce_score.py lce SEED`, without the prior.

The reported scoring with the prior, `lce_score.py lce s42,s1337,s2024 fuse=0.5`, was started by hand; the command is recorded in `heldout/ho_score_check.sh`, line 24 (and, for the frozen copy, in `site_recalibration/sc_score.sh`). It is not in the queue file.

**Held-out read (2026-10-24/25), in order:**

1. `ho_build.py --split val --check`.
2. `ho_build.py --split test|breast --out heldout/<split>`.
3. `ho_glasses.sh GPU` (line 280).
4. `ho_evid.py test` and `ho_evid.py breast`.
5. The decodes, in the order of the queue file. For `s` in `s42 s1337 s2024`:
   - lines 281-283: `ho_dep.sh G s 'none nometa swap' test` (the baseline generator);
   - lines 285-287: `ho_dep.sh G s 'metaonly imgswap' test`;
   - lines 288-290: `ho_dep.sh G s 'f_size sc050 sc200 agep20 agem20' test`;
   - lines 291-293: `ho_dep.sh G s 'none nometa swap sc050 sc200' breast`;
   - lines 294-296: `ho_eyes.sh d256evcf3 s G 'none nometa swap' test`;
   - lines 297-299: `ho_lce.sh s G test`;
   - lines 300-302: `ho_eyes.sh d256ev3sa s G 'none nometa swap' test`;
   - lines 303-305: `ho_eyes.sh d256evcf3 s G 'metaonly imgswap' test`;
   - lines 306-308: `ho_eyes.sh d256ev3sa s G 'metaonly imgswap' test`;
   - lines 309-311: `ho_eyes.sh d256evcf3 s G 'f_size sc050 sc200 agep20 agem20' test`;
   - line 312: `ho_breast.sh G`, an orchestration script that is not released (Section 9): it runs `ho_glasses.py --split breast`, `ho_evid.py breast` and a coverage check, then queues the BrEaST decodes (read from the script);
   - lines 313-315: `ho_eyes.sh d256evcf3 s G 'none nometa swap sc050 sc200' breast`;
   - lines 316-318: `ho_lce.sh s G breast`;
   - lines 319-328: `ho_eyes.sh d256evcf3 s G CELL test` with one of the cells `f_size`, `sc050`, `sc200`, `agep20`, `agem20` per line, for `s42` and `s2024` (job names ending in `_c`).

   `ho_score_run.sh` requires the baseline generator's decodes on test of the ten cells `none`, `nometa`, `swap`, `metaonly`, `imgswap`, `f_size`, `sc050`, `sc200`, `agep20` and `agem20` (444 rows each), and on BrEaST of `none`, `nometa`, `swap`, `sc050` and `sc200` (118 rows each), in `reveal_esd/heldout/<split>/gen_<cell>_<seed>.jsonl` below the root; lines 281-283, 285-290 and 291-293 queue them. The job names of lines 285-311 and 313-318 are those that the orchestration scripts `ho_after_glasses.sh` and `ho_breast.sh` write (not released, Section 9). No script in the snapshot writes the job names of lines 280-283 and 319-328.
6. `ho_score_run.sh`, started by the orchestration script `ho_score_wait.sh` (not released), and after unsealing `ho_breast_score.sh`. They are not in the queue file.

**Site recalibration:**

1. `sc_inputs.py build`, `glasses`, `evid`, run by the orchestration script `sc_prep_job.sh` (not released; line 364).
2. `ho_eyes.sh d256evcf3 s G 'none swap' breast_dev` (lines 365-367).
3. `ho_lce.sh s G breast_dev` (lines 368-370). `sc_prep_job.sh` writes the job names of lines 365-370.
4. `sc_score.sh`, started by `sc_wait.sh` (not released). It is not in the queue file.

**Comparison.**

1. `zs_smoke.sh GPU` (lines 329, 331 and 341; line 330 restricts it to `hmflash_27b huatuo_7b`).
2. For each model (`qwen35_9b`, `internvl35_8b`, `lingshu_i8b`, `huatuo_7b`, `hmflash_27b`, `qwen38_27b`), two queue lines, written by `zs_gate.sh` (lines 342-353):
   - `zs_job.sh MODEL SPLIT 'none nometa swap' GPU` for test, breast and val, or `zs_job.sh MODEL SPLIT metaonly GPU` for the same splits;
   - then `zs_score.py SPLIT zs:MODEL` for val, test, primary and breast.
3. Fine-tuned models: `xf3_job.sh TAG SEED GPU BASE_DIR` with the tags `q35`, `xf38` and `hmf` (lines 332-340). `BASE_DIR` is `$SURB_ROOT/mm_uncbirads/checkpoints/backbones/` followed by `Qwen__Qwen3.5-9B`, `Qwen__Qwen3.8-27B` and `ZJU-AI4H__Hulu-Med-Flash-Preview-27B`. The lines give no fifth argument, so the splits are the default `val test breast`.
   - The `xf38` adapters and their validation decodes came from `xf2_job.sh xf38 SEED GPU` (lines 59, 65, 117-118 and 127-128).
4. Scoring: `score_depgen.sh`, `score_ft_wait.sh`, `zs_pair.sh`, `run_meteor.sh`. They are not in the queue file.

**Record interventions and causes.**

- Record interventions on the baseline generator: `motiv_nometa.sh GPU [SEED]` (lines 32-33), `motiv_fields.sh GPU SEED` (lines 37-39), `motiv_cond.sh GPU SEED CELLS` (lines 47-49, 89-91, 94-96 and 102), `dline_job.sh GPU SEED` (lines 361-363), `imgA_job.sh GPU SEED` (lines 397-399) and `rmask_job.sh GPU SEED` (lines 66-71, 75-77 and 81). `motiv_more3.sh` is not in the queue file.
- Channels: `rung3_job.sh M SEED GPU` for `d256evcf3` and `d256ev3` (lines 415-420).
- Pretraining prior: `ctx_zs_job.sh hulu|qwen38 GPU`, the zero-shot base models (lines 100-101).
- Reference readouts: `eyes_probe_job.sh GPU` (line 119). `run_cond4.sh` is not in the queue file.
- Predictivity intervention: `cause_job.sh` (above), `auto_job.sh M SEED GPU` for the reading-line cells (lines 396 and 400-410), and `sp_job.sh sp14 $SURB_ROOT/mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B GPU 2` (line 40).
- The 20-year age shift of `d256perm`, `sp14perm` and `sp14` at `s42` ran through a wrapper that is not released (queue file lines 393-395, not in `docs/QUEUE_LINES.tsv`). It runs `EYES_CONDS="none agep20 agem20" EYES_TAG=_age bash setup/eyes_job.sh M SEED GPU` (read from the wrapper).

**Analyses.**

- **Shortcut uncertainty:** `su_smoke_job.sh d256evcf3su s42 GPU` (line 480); `suval_job.sh M SEED GPU` (lines 487-498); `su_post.sh`.
- **Matched specificity:**
  - `tfree_job.sh M SEED GPU` (cells `none,swap`), for `d256evcf3`, `d256evcf3r` and `d256ev3sa` in the first build, and for `d256ev3` and `d256sa` in the second build. The queue lines run them through `launchers/analysis/tfree_01a726719356_job.sh` (lines 500-508) and `tfree_ba45e7254b54_job.sh` (lines 510-515), after the smokes of lines 499 and 509;
  - then `tfree_boot.py --reps 2000`, with `--expect <first-build result>` in the second build.
- The CPU analyses below have no line in the queue file.
- **`add1114_cpu.sh`:**
  - `RB_EXTRA_VARIANTS='d256evcf3blank d256evcf3cor d256evcf3bn d256evcf3bnv' rb_ablate.py`;
  - `eyes_sensspec.py --configs d256evcf3,d256evcf3r,d256ev3sa,d256sa --pairs d256evcf3:d256evcf3r,d256evcf3:d256ev3sa,d256evcf3:d256sa --reps 2000`.
- **Joint licence:** `bash copula_job.sh`, which runs the selftest and then `--root ROOT --out RUN --mirror STATUS --stamp STAMP`.
- **Post hoc:** `bash posthoc1116_cpu.sh`, which runs `posthoc_vc.py SET expected.json check|run` for primary, all and breastlab.
- **Reference readouts:** `run_cond4.sh`; `eyes_condprobe5.py [--sets rel720,dep256] [--reps 1000]`.
- **Ablation text measures:**
  1. `abl_text_1107.py prep CODE_DIR RUN_DIR SPLITS`;
  2. `echo SPLITS > RUN_DIR/splits.txt`;
  3. `abl_text_1107.sh`. The splits are val by default; val, test and primary for the swapped-record row.
- **`ss_job.sh`:** the values of `SS_CONFIGS` and `SS_PAIRS` for `eyes_ss2-4` are not in the queue file; no queue line runs `ss_job.sh`.
- **Small network:** `run_pm1.sh`, `run_01.sh`.

**Generated negatives.**

- Wrapper: `gen_job.sh NAME GPU SCRIPT ARGS`.
- Training lines v1, v2 and v3 of the image generator: lines 424-426, `gen_job.sh train_vK {G} $SURB_ROOT/reveal_esd/code/gen_train.py --tag vK ...`; v2 and v3 start from a checkpoint of the version before. `gen_v3_chain.sh` writes line 426. The pilots are `gen_pilot_v1.sh`, `gen_pilot2.sh`, `gen_pilot5.sh` and `gen_wait_v4.sh`.
- Production: `gen_full_smc.sh smcfull CKPT LAM`, then `gen_full_post_smcfull.sh`.
  - Per the paper, the run used the v4 checkpoint after 8000 steps and `LAM 7.343,4.89,3.978`.
  - The v4 training line and the `gen_full_smc.sh` invocation are not in the queue file. `gen_wait_v4.sh` waits for the flag of a `gen_job.sh` run named `trainv4`.

**Scripts without a launcher in the snapshot.** These were started by hand; the usage is in each docstring.

- Evaluation and analysis: `ref_img.py`, `meteor_abl_1111.py`, `neg_audit.py`, `label_audit.py`, `eyes_condprobe5.py`, `fig_data2.py`, `rb_metrics.py final|argmax`, `rb_extra.py`, `analysis/readout_mask/rmask_make.py`.
- Interventions: `motiv_make.py`, `mk_imgswapA.py`.
- Generated negatives: `gen_data.py`, `gen_d0.py`, `gen_d1.py`, `gen_d2.py`, `neg_tables.py`, `genvar_dry.py`.
- Other: `lce_pre.py`, `figx_1111.py`.

### 8.1 Queue lines

- `docs/QUEUE_LINES.tsv` holds the released lines of the as-run queue file `setup/jobs.tsv`. Its columns are tab-separated, with a header:
  - `asrun_line`: the line's position in the as-run file;
  - `priority`, `name`, `gpu_mib`, `command`: the four as-run columns in their as-run order, with `{G}` for the GPU index;
  - `note`: empty, except on the two lines described below.
  The only change to the as-run text is the server root, written as `$SURB_ROOT`.
- The position shows the order of the lines in the file. Several scripts rewrote the whole file when they added lines, so the position does not record when a job ran. Every job name of the file is also listed in `setup/jobs.done` (not released); the scheduler does not relaunch a name listed there (comment in `launchers/necessity_training/su_smoke_job.sh`).
- Rule. A line is released when every launcher that its command runs is in this release and the run is reported in the paper or named in this README. For the launchers that start several kinds of run, this means:
  - `eyes_job.sh`: the arms of the table above (with `genvar_job.sh` and `cause_job.sh` for the arms marked there);
  - `eyes_glasses_job.sh`: the folds `g_cfb0-4`;
  - `beam_job.sh`: `gbb` at its three seeds;
  - `lce_job.sh`: the chain `lce`;
  - `gen_job.sh`: the training lines v1-v3 of the image generator;
  - `motiv_cond.sh`: the cell sets that contain reported or named cells (`meas ownsize`; `imgswap metaonly blanknometa`; `sc025 sc050 sc080 sc125 sc200 sc400`).

  Every line of the other released launchers is released. Lines that queue a released command again under another job name are kept.
- Exception: lines 312 and 364 run the orchestration scripts `ho_breast.sh` and `sc_prep_job.sh`, which are not released (Section 9). They are quoted with a note.
- Exception: line 120, `eyes_job.sh sp14 s42`, is not released, although the `sp14` control is reported. It decodes the five standard validation cells of the control at `s42`. Line 377 (`cause_job.sh sp14 s42`) runs the same `eyes_job.sh` command, which skips a cell whose decode is already complete (`eyes_job.sh` line 82); the queue file does not show which of the two lines wrote the decodes.
- Counts. The queue file has 515 lines; 345 are released: 343 that run released launchers and the 2 noted lines. The other 170:
  - 93 lines run released launchers and are not released: `beam_job.sh` 32 (verifier variants), `eyes_job.sh` 32 (31 lines for generator arms of earlier designs, and line 120, see the exception above), `motiv_cond.sh` 16 (cell sets of earlier designs), `eyes_glasses_job.sh` 10 (view and head ablations of the verifier, and folds trained without BUSI), `lce_job.sh` 3 (the chain variant `lces`).
  - 77 lines run 21 launchers that are not released:
    - 27 lines ran evidence-first models of the earlier system through six launchers (Section 5); 11 of these lines ran through one wrapper of the released `ef_job.sh`. The paper compares a confidence gate on that earlier system (Supp. S8.7); which of these lines produced the reported numbers is not recorded in the queue file;
    - 3 lines (393-395) decoded the 20-year age shift, which the paper reports (Section 8, Record interventions and causes);
    - the other 47 lines started earlier designs, pilots and checks that the paper does not report.

  Whether a run is reported was read from the paper and from the launchers' header comments.
- What the queue file does not hold:
  - the v4 training line of the image generator and the `gen_full_smc.sh` invocation of the production run;
  - `SS_CONFIGS` and `SS_PAIRS` behind `eyes_ss2-4`;
  - the scoring of the held-out read and of the site recalibration, and the chain's scoring with the prior (Section 8);
  - any line that names one of these released launchers directly. Some of them are started by other launchers, for example the `g_*` scripts through the shims of lines 499-515, `enc_cmp.sh` through `enc_cmp_job.sh`, `beam_cmp.sh` through `beam_job.sh`, `su_post.sh` through `su_smoke_job.sh`, `eval_ef.sh` through `ef_job.sh`, and `ef_job.sh` through a wrapper that is not released. The launchers: `busi_smoke.sh`, `beam_cmp.sh`, `enc_cmp.sh`, `evid3_chain.sh`, `rep_chain.sh`, `genadd_chain.sh`, `genvar_smoke.sh`, `eyes_job_pre_sa_20261022.sh`, `motiv_more3.sh`, `run_cond4.sh`, `run_autoboot.sh`, `ss_job.sh`, `abl_text_1107.sh`, `score_depgen.sh`, `score_ft_wait.sh`, `zs_pair.sh`, `zs_gate.sh`, the six `gen_stage4_post_*.sh`, `su_post.sh`, `ef_job.sh`, `eval_ef.sh`, the seven launchers of `launchers/gcf/` other than `gen_job.sh`, `run_meteor.sh`, `ho_score_run.sh`, `ho_score_check.sh`, `ho_breast_score.sh`, `sc_score.sh`, `copula_job.sh`, `posthoc1116_cpu.sh`, `add1114_cpu.sh`, the scripts in the two `g_*` build folders of `analysis/validation_additions_1114/`, and `small_network/run_pm1.sh` and `run_01.sh`. Section 8 gives their invocation where a file records it.

## 9. What cannot be reproduced, and what a reader should know

- **Reproduction.**
  - The following need the in-house data and cannot be reproduced from this repository: the training of the verifier, of every generator and of the chain; every validation and test number; the generated negatives.
  - The BrEaST numbers also need our trained weights, besides the public images, and the reading line of the BrEaST prompts, which was written by code that is not released.
  - BrEaST records are built from the dataset's fields by `upstream/build_breast_manifest.py`: the size is computed from the bounding box of the dataset's lesion mask (the first tumour mask listed for the frame) and the pixel size, the age is taken from the dataset, and side and clock position are given as not provided. The held-out code reads these records from `reveal_etsp/verbal3_manifests/breast/test.jsonl`. A script of the predecessor system that is not released writes that file from the builder's output (read from its code and from the command that calls it). By its docstring it adds the reading line and copies everything else in the row, so the mask path and the size are carried over. On BrEaST the lesion box given to the verifier is the bounding box of the same mask, not that of the localization network: `heldout/ho_glasses.py` (and `site_recalibration/sc_inputs.py`) take it from the manifest's mask path through `mask_box` of `verifier/eyes_extern.py`.
  - The chain's measured size (`chain/esd_lc.py`, class `Geo`) reads lesion boxes only from the ROI index, keyed by image path; a frame without an entry gets no measurement. Whether that index holds entries for the BrEaST frames cannot be seen from the released code, so which box the chain's measured size used on BrEaST is not stated here.
  - Several input files of reported results have no builder in this release: the reading-line cells `val_noauto`, `val_recordonly` and `val_blanknometa`, the cell `meas`, and the read-out-mask cells `val_rm_*` (Section 5).
  - Runs from this repository alone, with `SURB_ROOT` set: the self-tests of `copula_chain.py` and `tfree_boot.py` (`--selftest`, synthetic data only).
  - `small_network/ntk_shortcut.py` runs on its own when it is called directly; it does not read `SURB_ROOT`. Its launchers `run_pm1.sh` and `run_01.sh` need the as-run tree, the interpreter `envs/reveal/bin/python` and the status folder.
  - `meteor_1111.py` has no stand-alone self-test. It looks for the vendored METEOR jar when it is imported, and it runs its check only after it has read the reference rows and a stored score file. It also needs Java.
- **Predecessor inputs.** The reading line and the lesion boxes of the ROI index are inputs produced by the predecessor system. `upstream/` holds three of its files, and none of them is complete on its own. The training code of the localization network and of the baseline generator is not in this release.
- **The earlier states of the generator trainer and its launcher.**
  - `necessity_training/esd_eyes.py` is the state of 2026-11-07.
  - The three SM adapters of the main results were trained on 2026-10-19/20 with an earlier state of this file. The earliest kept state is a copy made on 2026-10-22, before the next edit; by date it is the code that was in place. It is released as `necessity_training/esd_eyes_pre_sa_20261022.py` (170 lines; as-run path `reveal_esd/code/esd_eyes_pre_sa_20261022.py`; the root rule changed its two root literals). Nothing in the snapshot shows whether the file changed between the training days and that copy.
  - The launcher state of the same day, `setup/eyes_job_pre_sa_20261022.sh`, is released as `launchers/necessity_training/eyes_job_pre_sa_20261022.sh`. Every line of it is also in the current `eyes_job.sh`, which adds arms and the `EYES_SMOKE` block (read with diff). The queue lines of the SM adapters (203-205) run `setup/eyes_job.sh`; nothing shows whether that file changed between the training days and the copy.
  - Both copies keep their as-run names, so the copy loop of Section 2 puts them next to the current files and does not replace them. The launchers call `esd_eyes.py`.
  - Later features are environment switches that were unset for SM. That the current file behaves the same under the SM settings was checked by reading the code, not by re-running it.
  - `heldout/esd_eyes_ho.py` was frozen on 2026-10-24 (the date in the registry's name). It equals the registered state of `esd_eyes.py`, which already holds the swapped-record augmentation, plus the inert held-out hook (read with diff). It is later than `esd_eyes_pre_sa_20261022.py`.
- **Released states that are later than the runs.** The dates below are the file dates of the snapshot listing, day only, in the server's local time. For a copy, the listing date can be the day of the copy or the date of the file it copied (one dated copy in the snapshot keeps an earlier date than its name); the name of each copy below carries a date.

  | Released file | Date of the released state | Runs it stands for |
  |---|---|---|
  | `necessity_training/esd_eyes.py` | 2026-11-07 | SM adapters (2026-10-19/20) and the later arms |
  | `necessity_training/esd_eyes_pre_sa_20261022.py` | 2026-10-22 (copy; name dated 20261022) | SM adapters (2026-10-19/20) |
  | `launchers/necessity_training/eyes_job_pre_sa_20261022.sh` | 2026-10-22 (copy; name dated 20261022) | SM adapters (2026-10-19/20) |
  | `common/eyes.py` | 2026-10-20 | verifier folds `g_cfb0-4` (date not recorded) and SM adapters (2026-10-19/20) |
  | `verifier/eyes_train.py` | 2026-10-27 | verifier folds `g_cfb0-4` (date not recorded; queue lines 193-197, whose job names end in `_1019`, as do those of the SM runs that `evid3_chain.sh` queued after the folds), and the held-out verifier read (2026-10-24/25) through `heldout/ho_glasses.py` |
  | `verifier/pre_enc_20261027/eyes_train.py` | 2026-10-26 (copy; folder name dated 20261027) | as `verifier/eyes_train.py`; the earliest kept state |
  | `verifier/eyes_extern.py` | 2026-10-26 | held-out read (2026-10-24/25), through `heldout/ho_glasses.py` (BrEaST boxes) and `heldout/ho_build.py` (the rule that selects the sealed half) |
  | `verifier/pre_enc_20261027/eyes_extern.py` | 2026-10-26 (copy; folder name dated 20261027) | as `verifier/eyes_extern.py`; the earliest kept state |
  | `chain/lce_score.py` | 2026-10-22 | validation scoring of the chain (date not recorded) |

  - The copies of `eyes_train.py` and `eyes_extern.py` in `verifier/pre_enc_20261027/` hold the files before the options of the encoder comparison were added; their listing date is 2026-10-26. They are the earliest copies of these two files in the snapshot listing. Nothing in the snapshot shows whether the files changed between the fold training or the held-out read and that date. No released code file names them. The current files differ from them only by the encoder options; with the default encoder (`hulu`) the code paths are the same (read with diff, not re-run). Three later copies of `eyes_train.py`, with listing dates 2026-10-26 and 2026-10-27, are in the snapshot and are not released.
  - For `chain/lce_score.py`, the authors compared the as-run file with the registry of the held-out read: it equals the registered state (Registries, below).
  - That the released states of `eyes.py`, `eyes_train.py` and `eyes_extern.py` behave as the states that ran, under the flags of the reported runs, was not re-run.
  - Dated backups of other files are not released.
- **Held-out copies.** The held-out numbers were produced by the frozen copies in `heldout/` (`*_ho.py`), not by the development files. The copies differ from them by inert environment hooks, and two of them were frozen from earlier states of their development files. The held-out read also imported development modules that were not frozen, for example `common/esd_gpu.py` and `common/esd_train.py` (through `heldout/ho_build.py` and `heldout/ho_glasses.py`) and `verifier/eyes_train.py` and `verifier/eyes_extern.py`. For the last two, the released states are later than the read (table above). The released `heldout/` files and `common/esd_gpu.py` are, as run, the last registered states (Registries, below); for twelve `heldout/` files an earlier state was registered first (below), and which state ran which held-out decode or score is not recorded.
- **What "held-out" and "sealed" cover.** The test split and the sealed half of BrEaST were read once for the present method, with the configuration frozen before the reading; an earlier version of this work had been scored on both. The released code shows decodes of the baseline (predecessor) system on both: `common/esd_lib.py` (`rec_path`) names its test decodes (`test_full`, `test_blank`, `test_mismatch`, `test_nometa`, `test_ce`) and its BrEaST decodes (`breast`, `breast_nometa`), and the docstring of `common/esd_gpu.py` says that its transforms were checked on the test split.
- **The blank-frame entry** of the evidence file comes from linear heads on frozen features (`verifier/eyes_evid.py`), not from the cross-fitted verifier.
- **The blank frame's path is a stored key.** The path of the blank frame (`BLANK_IMG` in `common/esd_gpu.py`) is written into data: `verifier/eyes_evid.py` writes it into the evidence file, `heldout/ho_build.py` into the `metaonly` cells, and `necessity_training/esd_eyes.py` looks the evidence line up by it. Its folder was renamed for this release (Section 1), so evidence and cell files written by the as-run code do not match the released code, even under the as-run root; they have to be rebuilt.
- **BUS-BRA** rows were used to train the final verifier folds, so the BUS-BRA option of `eyes_extern.py` is not an external test. BrEaST is the only external set.
- **Unsealing.** `heldout/ho_breast_lab.py` and `ho_breast_score.sh` were written after the sealed BrEaST half had been read once; the registry of the held-out read marks both "after unsealing".
- **Report fragments in the status folder.** Three pre-run checks write the first characters of a few generated reports of in-house validation cases into `reveal_status` (Section 2). The header comment of `launchers/baselines/zs_smoke.sh` says that the generated texts stay on the training server; its own code writes these fragments into the status folder.
- **The read-out mask hook.** `analysis/readout_mask/rmask_hook.py` changes `PIL.Image.open` for a whole environment when it is installed through a `.pth` file. It is released to document what ran; do not install it in a shared environment.
  - The released hook reads `SURB_ROOT` at import, outside its error handling. Installed where the variable is unset, it makes Python report a `KeyError` from the `.pth` file at every interpreter start; the as-run hook was silent.
  - The `.pth` file, the launcher of `rmask_make.py`, the builders of the `val_rm_*` cells and the OCR package overlay (its package list is in Section 6) are not in this release.
- **Machine name in a local log.** `copula_chain.py` prints the name of the machine it runs on (`socket.gethostname()`) into its local run log.
- **Internal notes.** Comments and docstrings refer to internal records that are not released:
  - the pre-registration notes `预注册_联合覆盖_20261108.md` and `预注册_验证集补充_20261114.md`, and the specification `联合覆盖_copula_20261108/spec.md`;
  - the reading rules of 2026-11-16 behind `analysis/posthoc_verifier_alone/b_e0357fec4439/posthoc_vc.py`;
  - the small-network design note `设计_小网络NTK实验.md`, with its `README.md` and `REVIEW.md`;
  - the folder `服务器快照_1105`, from which reference values were copied.

  The words "pre-registered" and "registered" in the code refer to internal dated records of this kind and to the two registries below. They are not a public registration.
- **Registries.** Two checksum registries are kept by the authors. They are not released, because they hold checksums of as-run files.
  - `REGISTRY_20261024.sha256` (as-run folder `reveal_esd/heldout`), for the held-out read. Its name carries the date 2026-10-24. Its entries were appended in steps; some are marked "v2", and the last two "after unsealing". Besides code, it registers the adapters, the five verifier folds, the evidence files and two checksum lists of the held-out inputs.
  - `REGISTRY_sitecal.sha256` (as-run folder `reveal_esd/sitecal`), for the site recalibration. Its code entries are marked "registered 10-27 before any development-half output"; it also registers the checksum list and the evidence file of the development half.
  - Registered code files and their place in this release. The authors compared each as-run file of the snapshot with the registry (private record). "Equal" means that the as-run file equals the last registered state of that name; for edited files the released copy differs from the as-run file by the rules of Section 10.
    - In `heldout/`, equal: `ho_build.py`, `ho_glasses.py`, `ho_glasses.sh`, `ho_dep.sh`, `ho_evid.py`, `ho_eyes.sh`, `ho_lce.sh`, `esd_eyes_ho.py`, `esd_lce_ho.py`, `lce_pre_ho.py`, `eyes_guard_ho.py`, `ho_score_check.sh`, `rb_metrics_ho.py`, `rb_extra_ho.py`, `rb_ablate_ho.py`, `fig_data2_ho.py`, `lce_score_ho.py`, `ho_primary.py`, `ho_score_run.sh`, `ho_breast_lab.py` and `ho_breast_score.sh`. Twelve of them are registered twice; the as-run file equals the second entry, which the registry marks "v2".
    - The first registered states of these twelve files are not in the snapshot and are not released. The snapshot does not record which state ran which held-out decode or score.
    - The registered `ho_after_glasses.sh` (one entry, equal to the as-run file), whose job names lines 285-311 carry, runs `ho_evid.py` without an argument (line 21) and then registers `evid_heldout.jsonl` (line 37). The released (v2) `ho_evid.py` requires `test` or `breast`. The registry holds no `evid_heldout.jsonl`; it holds `evid_heldout_test.jsonl`, the file that the v2 `ho_evid.py test` writes, and `evid_heldout_breast.jsonl`.
    - `code/esd_gpu.py`, `code/esd_lce.py` and `code/lce_score.py`, released as `common/esd_gpu.py`, `chain/esd_lce.py` and `chain/lce_score.py`: equal.
    - `code/esd_eyes.py`: the released `necessity_training/esd_eyes.py` (state of 2026-11-07) is not the registered state. The registered state equals a dated copy that is in the snapshot and not released (`reveal_esd/code/pre_sizeperm_20261027/esd_eyes.py`). The held-out decodes ran `heldout/esd_eyes_ho.py`.
    - In `site_recalibration/`: `sc_inputs.py`, `sc_lab.py`, `sc_recal.py` and `sc_score.sh`, equal.
  - Registered files that are not released:
    - five orchestration scripts. `ho_after_glasses.sh`, `ho_breast.sh` and `sc_prep_job.sh` each append a line to a log of another project; `ho_score_wait.sh` looks up running processes by a user name; `sc_wait.sh` waits for the six development-half decodes and then runs `sc_score.sh`. The queue lines that run `ho_breast.sh` (312) and `sc_prep_job.sh` (364) are in `docs/QUEUE_LINES.tsv` with a note (Section 8.1);
    - three patch scripts, `ho_patch.py`, `ho_score_patch.py` and `ho_score_patch2.py`, which wrote the frozen `*_ho.py` copies.
- **Recorded checksums and missing inputs.**
  - Some files record checksums of files as they ran. For edited files these do not match the released copies.
  - `posthoc_vc.py` reads `expected.json`, which is released next to it, byte for byte from the second snapshot. It holds aggregate numbers only. For each set (`primary`, `all`, `breastlab`): per repeat, the κ, sensitivity, specificity and flips of chain + prior; 41 quantiles of κ for each record cell; the 8 paired P values of chain + prior against the chain; and κ, sensitivity, specificity and number of cases of the verifier alone.
  - The second `tfree` build needs the first build's result file, which is not in this release.

## 10. Checking this release against the as-run files

- `docs/PROVENANCE.tsv` has a header and one row per released file from the snapshots (214 code files and `expected.json`): the release path; the sha256 and the size in bytes of the released file; `identical` or `edited`; and the identifiers of the rules applied.
- Rules:

  | Rule | Change |
  |---|---|
  | S1 | the status and result folder, which lay outside the root, became `<root>/reveal_status` |
  | S2 | Python string literals that start with the root, in `.py` files and in the Python heredocs of `.sh` files |
  | S3 | the root in one docstring, written as `$SURB_ROOT` |
  | S4 | the root in shell code, written as `${SURB_ROOT:?}` |
  | F1 | one launcher: its status path, and the deleted line (Section 1) |
  | F2 | one launcher: progress messages and the target of a free-space check |
  | F3 | one alternative of an error-masking regular expression |
  | F4 | one docstring |
  | N1, N2 | remarks about approvals |
  | N3 | references to private tools and message identifiers |
  | N4 | names of machines in comments, docstrings and one output string |
  | N7 | the folder name of the blank frame |
  | N8 | a log-file name |
  | N9 | a file name |

  Every F and N rule changes or deletes single lines, except N9, which renames a file. Not every number is used. In `docs/PROVENANCE.tsv` some identifiers carry a letter that names a group of lines within the rule (for example `N1a`, `N4g`); the table above gives the rule.
- The authors checked every edited file against the file that ran. Undoing S1-S4 and the single-line edits gives back the as-run file byte for byte, and its sha256 then equals the value recorded on the server. That check uses a private record (the as-run checksums and the removed text). It cannot be repeated from this repository, and the as-run checksums are not published.
- The 23 files marked `identical` are byte for byte the files that ran.
- `docs/QUEUE_LINES.tsv` and `docs/environment_second_interpreter_pip_freeze.txt` were checked against the second snapshot: each queue row, with `$SURB_ROOT` written back as the root, equals the as-run line its first column names, and the freeze file equals the freeze block of the environment capture.

## 11. Licence and third-party material

Licence: MIT. The text is in the file `LICENSE`.

- No third-party source file is redistributed.
- Two negatives baselines are our re-implementations of published procedures: the cropped rejected image of mDPO, and the noise schedule of VCD. `esd_eyes.py` names their sources.
- Base models, datasets, pycocoevalcap and METEOR keep their own licences.

## 12. Citation

The authors, the title of record and the DOI will be added at publication. There is no `CITATION.cff` file yet.
