# Report

Written by `python -m src.pipeline` on 2026-12-31 23:09 UTC, code version `d6c3ed2`
(`git rev-parse --short HEAD:src`). Do not edit: the next run replaces this file.
Brackets hold 95% intervals from resampling whole groups of votes.

## Summary

1. **Which answer will a person prefer?** **Passed.** Blend of five had the lowest validation loss. On 40,688 later votes its
   ROC-AUC is 0.690, against 0.681 for the strongest baseline (Embedding router (v1)). Log loss falls by 0.0029 [0.0022, 0.0037].
2. **How long will the answer be?** **Passed.** LightGBM explains 51% of the variance in log tokens, against 17% for the average by model
   and prompt type.
3. **Do the new models route better than the version 1 table?** **Not passed.** Net utility changes by 0.46 [-1.35, 2.17] points.
   Live recommendations therefore use: prompt-type table (v1).
4. **How long does a router stay good when new models arrive?** By published ratings, a router set up once is on average 2.9 points behind the best model at the start and
   11.1 points behind after 12 months. Re-tuned monthly it stays at 3.6.
5. **Do published ratings predict real votes on 2026 models?** **Passed.** On 1,567 website-building votes, ratings published before the votes beat a
   coin flip by 0.0247 [0.0195, 0.0308] log loss. **Does the 5-point limit hold on those votes?** **Not passed.** The picked model lost -2.1 [-11.5, 7.6] points.

## Data

- 135,624 human votes from 2025-04-17 to 2025-07-24. The last 30% by time are the test period.
- Inputs with a large shift (PSI above 0.25): 11 from arena to WildChat, 1 from training to validation. Real chat traffic differs from arena prompts, so results on arena votes do
  not carry over to other traffic without a check.

## Preference models on later votes

| Model | Validation loss | Log loss | ROC-AUC | PR-AUC | F1 | Calibration error | Gain over baseline |
|---|---|---|---|---|---|---|---|
| Leaderboard, frozen | 0.6689 | 0.6684 | 0.6734 | 0.6572 | 0.624 | 0.0054 | -0.0030 [-0.0036, -0.0024] |
| Prompt-type table (v1) | 0.6687 | 0.6678 | 0.6747 | 0.6600 | 0.626 | 0.0072 | -0.0024 [-0.0029, -0.0017] |
| Embedding router (v1) | 0.6663 | 0.6655 | 0.6807 | 0.6676 | 0.632 | 0.0046 | 0.0000 [0.0000, 0.0000] |
| Leaderboard, refitted daily | 0.6689 | 0.6668 | 0.6791 | 0.6623 | 0.630 | 0.0060 | -0.0013 [-0.0021, -0.0005] |
| Linear | 0.6677 | 0.6656 | 0.6819 | 0.6664 | 0.630 | 0.0064 | -0.0001 [-0.0008, 0.0006] |
| LightGBM | 0.6659 | 0.6634 | 0.6876 | 0.6731 | 0.633 | 0.0065 | 0.0021 [0.0013, 0.0028] |
| XGBoost | 0.6662 | 0.6634 | 0.6872 | 0.6728 | 0.635 | 0.0073 | 0.0021 [0.0013, 0.0028] |
| CatBoost | 0.6659 | 0.6632 | 0.6880 | 0.6742 | 0.634 | 0.0074 | 0.0022 [0.0015, 0.0030] |
| Neural network | 0.6659 | 0.6635 | 0.6883 | 0.6745 | 0.634 | 0.0131 | 0.0019 [0.0012, 0.0027] |
| Blend of five | 0.6654 | 0.6625 | 0.6895 | 0.6759 | 0.635 | 0.0070 | 0.0029 [0.0022, 0.0037] |

Gain is the drop in log loss against Embedding router (v1). One vote is one person's taste, so even a perfect model could not come near an AUC of 1.

By model novelty, Blend of five against the baseline: both known: 0.0015 [0.0008, 0.0021] on 30,971 votes; one is new: 0.0075 [0.0052, 0.0095] on 9,717 votes.

## Cost models on later answers

| Model | Validation RMSE | RMSE (log) | R² (log) | MAE, tokens | Median error | Error in total tokens |
|---|---|---|---|---|---|---|
| Model average | 1.0522 | 1.0806 | 0.124 | 578 | 50% | -2.9% |
| Model and prompt-type average | 1.0228 | 1.0544 | 0.166 | 559 | 49% | -2.4% |
| Linear | 0.8652 | 0.8924 | 0.403 | 480 | 44% | -2.4% |
| LightGBM | 0.7974 | 0.8118 | 0.506 | 428 | 37% | +0.3% |
| XGBoost | 0.7981 | 0.8112 | 0.506 | 427 | 37% | +0.5% |
| CatBoost | 0.7991 | 0.8136 | 0.503 | 431 | 38% | -0.3% |
| Neural network | 0.8242 | 0.8376 | 0.474 | 440 | 39% | +4.7% |

The 90% interval shown for a live prediction held 89.7% of later answers.

## What the inputs add

Ablation uses LightGBM on the validation folds. "+" rows are compared with the row before, the others with the full model. Positive is better.

Preference:

| Change | Loss | Improvement |
|---|---|---|
| + prompt shape | 0.6698 | 0.00086 [0.00053, 0.00126] |
| + prompt type | 0.6697 | 0.00009 [-0.00014, 0.00033] |
| + meaning | 0.6692 | 0.00050 [0.00021, 0.00079] |
| + time | 0.6690 | 0.00017 [0.00007, 0.00029] |
| + history | 0.6670 | 0.00206 [0.00146, 0.00265] |
| + target encoding | 0.6662 | 0.00075 [0.00053, 0.00098] |
| + price | 0.6661 | 0.00010 [-0.00003, 0.00022] |
| + interactions | 0.6660 | 0.00015 [0.00001, 0.00028] |
| without identity | 0.6661 | -0.00018 [-0.00032, -0.00003] |
| without prompt shape | 0.6662 | -0.00020 [-0.00035, -0.00005] |
| without prompt type | 0.6659 | 0.00006 [-0.00006, 0.00019] |
| without meaning | 0.6675 | -0.00151 [-0.00180, -0.00124] |
| without time | 0.6660 | -0.00008 [-0.00021, 0.00004] |
| without history | 0.6659 | 0.00011 [-0.00011, 0.00034] |
| without target encoding | 0.6668 | -0.00080 [-0.00102, -0.00056] |
| without price | 0.6661 | -0.00009 [-0.00022, 0.00004] |
| without interactions | 0.6661 | -0.00015 [-0.00028, -0.00001] |
| training without ties | 0.6670 | -0.00108 [-0.00135, -0.00081] |
| without A/B symmetry | 0.6664 | -0.00049 [-0.00077, -0.00019] |
| + answer length and format (leaky, not deployable) | 0.6566 | 0.00934 [0.00841, 0.01029] |

Cost (RMSE on log tokens; improvement in squared error):

| Change | Loss | Improvement |
|---|---|---|
| + prompt shape | 0.9435 | 0.2178 [0.2066, 0.2288] |
| + prompt type | 0.9065 | 0.0684 [0.0629, 0.0742] |
| + meaning | 0.7970 | 0.1865 [0.1781, 0.1947] |
| + time | 0.7991 | -0.0033 [-0.0050, -0.0016] |
| + history | 0.7981 | 0.0016 [0.0000, 0.0034] |
| + target encoding | 0.7989 | -0.0013 [-0.0029, 0.0002] |
| + price | 0.7982 | 0.0011 [-0.0004, 0.0025] |
| + interactions | 0.7975 | 0.0012 [-0.0003, 0.0027] |
| without identity | 0.7989 | -0.0023 [-0.0037, -0.0007] |
| without prompt shape | 0.8119 | -0.0232 [-0.0259, -0.0204] |
| without prompt type | 0.7986 | -0.0018 [-0.0034, -0.0002] |
| without meaning | 0.9058 | -0.1845 [-0.1924, -0.1763] |
| without time | 0.7965 | 0.0015 [-0.0002, 0.0031] |
| without history | 0.7969 | 0.0010 [-0.0006, 0.0025] |
| without target encoding | 0.7983 | -0.0012 [-0.0028, 0.0004] |
| without price | 0.7980 | -0.0008 [-0.0022, 0.0008] |
| without interactions | 0.7982 | -0.0012 [-0.0027, 0.0003] |

Knowing the length and formatting of the answers would cut log loss from 0.6660 to 0.6566. That information does not exist before the answer does, so any
router benchmark that uses it is flattering itself.

Strongest inputs by SHAP, preference: `te_topic`, `te_seg`, `h_rate`, `h_bt_28d`, `h_rate_7d`. Cost: `pc_01`, `te_len_seg`, `pc_04`, `pc_02`, `ps_non_latin`.

## Routing on later votes

Setting: 2 points of quality may be lost, best estimate of hidden tokens, prices of 2025-09-01.

| Router | Quality lost | Saved | Utility against v1 table |
|---|---|---|---|
| Prompt-type table (v1) | 1.57 [0.37, 2.75] | 27.3 [24.8, 29.7]% | 0.00 [0.00, 0.00] |
| New preference and cost models | 3.01 [1.38, 4.86] | 48.6 [46.3, 51.0]% | 0.46 [-1.35, 2.17] |
| New models, history frozen | 3.32 [1.61, 5.08] | 46.3 [43.9, 48.8]% | -0.06 [-1.83, 1.69] |
| New preference model only | 2.83 [0.96, 4.85] | 32.2 [29.2, 35.2]% | -0.82 [-2.77, 1.03] |
| New cost model only | 3.10 [1.56, 4.57] | 52.0 [49.8, 54.2]% | 0.67 [-0.87, 2.22] |
| Leaderboard, refitted daily | 0.86 [-0.33, 2.00] | 20.5 [18.1, 22.8]% | 0.10 [-1.36, 1.56] |

## Models of 2026 on newer votes

6,390 votes from 2026-07-01 to 2026-07-31 (`lmarena-ai/arena-webdev-preferences`), all on building websites. A vote counts when both models have a published `coding` rating.

| Ratings of | Votes | Models | ROC-AUC | Gain over a coin flip (log loss) | Same with `overall` ratings | Real gap per rated gap |
|---|---|---|---|---|---|---|
| 2026-06-25 | 1,567 | 33 | 0.654 | 0.0247 [0.0195, 0.0308] | 0.0275 [0.0225, 0.0333] | 2.3 [1.9, 2.7] |
| 2026-12-28 | 2,965 | 41 | 0.678 | 0.0269 [0.0231, 0.0308] | 0.0286 [0.0245, 0.0327] | 2.9 [2.5, 3.3] |

What the recommender's rule would have picked, against the best-rated model (claude-opus-4-6), with ratings and prices from before the votes:

| Limit, points | Pick | Points lost by rating | Points lost on votes | Saved | Limit holds |
|---|---|---|---|---|---|
| 2 | claude-opus-4-6 | 0.0 | 0.0 [0.0, 0.0] | 0% | yes |
| 5 | claude-sonnet-4-6 | 4.7 | -2.1 [-11.5, 7.6] | 40% | not shown |
| 8 | mimo-v2.5-pro | 5.2 | 14.9 [3.6, 24.4] | 87% | not shown |

Ratings order the models correctly more often than not, but understate how far apart they are on this task. A real loss can be larger than the one a recommendation shows.

## Limits

- Version 1 had already used this test period, so it is not fully untouched. The rules in `PROGRESS.md` were fixed before any version 2 model was trained.
- Votes come from arena visitors in spring and summer 2025. Every voted-on model is from 2025.
- Recommendations for models on sale now rest on published ratings. They assume all models write equally long answers. The only vote-level test covers
  one month and one kind of task, and nobody knows how those votes were selected.
- Hidden reasoning tokens are measured for 3 models and assumed for the rest. Measure them on your own bills.
- 3 of the cost models stopped at the cap of 1,500 trees. A longer search might do slightly better.
- The probability interval covers uncertainty in the fitted model only.
- Version 1's audit, with its own tables, is in `docs/index.html`.
