# Exploratory temporal-consistency shared-risk survival experiment

This controlled experiment freezes each fold's selected shared-risk feature set, architecture, preprocessing, baseline-hazard initialization, learning rate, dropout, weight decay, and seed. Only the training-only temporal lambda varies. Validation NLL is unregularized; outer-test rows are evaluated only after selection. Conclusions are exploratory.

## Selected lambda by fold

| fold_number | selected_lambda_id | selected_temporal_lambda | selected_candidate_id | best_epoch | best_validation_nll | weighted_test_nll | event_landmark_mae_expected_rul | event_landmark_mae_median_rul |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | lambda_1 | 1.0000 | shared_core_hidden16_8 | 1 | 0.9631 | 1.6015 | 102.8238 | 146.9688 |
| 2 | lambda_0 | 0.0000 | shared_core_hidden16_8 | 1 | 0.7698 | 1.5639 | 52.7283 | 47.9375 |
| 3 | lambda_0 | 0.0000 | shared_protocol_hidden16_8 | 223 | 1.2334 | 1.6237 | 22.1664 | 22.8467 |
| 4 | lambda_001 | 0.0100 | shared_core_hidden16_8 | 500 | 0.8006 | 0.8959 | 51.5139 | 57.5417 |
| 5 | lambda_001 | 0.0100 | shared_core_hidden16_8 | 500 | 0.7625 | 0.8639 | 22.3091 | 22.9167 |

## Lambda-zero reproduction

| fold_number | maximum_oof_prediction_difference | maximum_fold_metric_difference | best_epoch_match |
| --- | --- | --- | --- |
| 1 | 0.0000 | 0.0000 | True |
| 2 | 0.0000 | 0.0000 | True |
| 3 | 0.0000 | 0.0000 | True |
| 4 | 0.0000 | 0.0000 | True |
| 5 | 0.0000 | 0.0000 | True |

## Five-model comparison

| model | evaluation_group | statistic | fold_number | metric | horizon_cycles | value | metric_scope |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear_discrete_hazard | all_batteries | fold_mean |  | event_landmark_expected_rul_bias |  | -0.9291 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | event_landmark_expected_rul_bias |  | 81.8813 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_bias |  | 41.9240 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_bias |  | 47.7630 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_bias |  | 48.1574 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 13.8852 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 10.7137 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 50.6684 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 35.0026 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 35.2253 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | event_landmark_expected_rul_mae |  | 17.3758 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | event_landmark_expected_rul_mae |  | 81.9138 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_mae |  | 43.5347 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_mae |  | 49.8492 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | event_landmark_expected_rul_mae |  | 50.3083 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 4.6949 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 10.6918 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 49.8471 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 32.7202 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 32.9435 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | event_landmark_median_rul_bias |  | -6.2648 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | event_landmark_median_rul_bias |  | 80.2509 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | event_landmark_median_rul_bias |  | 35.3591 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | event_landmark_median_rul_bias |  | 48.5472 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | event_landmark_median_rul_bias |  | 51.4876 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_median_rul_bias |  | 11.4197 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_median_rul_bias |  | 46.4453 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_bias |  | 57.9667 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_bias |  | 60.0543 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_bias |  | 60.1462 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | event_landmark_median_rul_mae |  | 15.6963 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | event_landmark_median_rul_mae |  | 81.3175 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | event_landmark_median_rul_mae |  | 41.7011 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | event_landmark_median_rul_mae |  | 56.7018 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | event_landmark_median_rul_mae |  | 59.6423 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_median_rul_mae |  | 6.8772 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | event_landmark_median_rul_mae |  | 45.3011 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_mae |  | 55.1974 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_mae |  | 51.5295 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | event_landmark_median_rul_mae |  | 51.1615 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 10.0000 | 0.2008 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 10.0000 | 0.1618 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 10.0000 | 0.1492 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 10.0000 | 0.1352 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | known_status_brier_score | 10.0000 | 0.1384 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0743 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0850 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.1045 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0781 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0843 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 20.0000 | 0.2888 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 20.0000 | 0.2317 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 20.0000 | 0.2070 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 20.0000 | 0.1831 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | known_status_brier_score | 20.0000 | 0.1838 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0976 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0821 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0905 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0680 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0688 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 50.0000 | 0.3234 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 50.0000 | 0.2787 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 50.0000 | 0.2677 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 50.0000 | 0.2135 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | known_status_brier_score | 50.0000 | 0.2172 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.0634 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.0155 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1733 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1212 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1190 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 100.0000 | 0.1363 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 100.0000 | 0.2186 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 100.0000 | 0.2351 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 100.0000 | 0.1761 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | known_status_brier_score | 100.0000 | 0.1793 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.0805 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.0322 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.2282 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.1420 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.1420 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 200.0000 | 0.0000 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | known_status_brier_score | 200.0000 | 0.1598 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 200.0000 | 0.0809 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | known_status_brier_score | 200.0000 | 0.1146 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | known_status_brier_score | 200.0000 | 0.1172 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.0000 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.0610 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1769 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1293 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1282 | exploratory |
| linear_discrete_hazard | all_batteries | fold_mean |  | weighted_test_nll |  | 1.9499 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_mean |  | weighted_test_nll |  | 1.3983 | exploratory |
| previous_selected_neural | all_batteries | fold_mean |  | weighted_test_nll |  | 1.5368 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_mean |  | weighted_test_nll |  | 1.3014 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_mean |  | weighted_test_nll |  | 1.3098 | exploratory |
| linear_discrete_hazard | all_batteries | fold_sample_sd |  | weighted_test_nll |  | 0.0964 | exploratory |
| nonparametric_discrete_hazard | all_batteries | fold_sample_sd |  | weighted_test_nll |  | 0.4434 | exploratory |
| previous_selected_neural | all_batteries | fold_sample_sd |  | weighted_test_nll |  | 0.5961 | exploratory |
| shared_risk_selected_neural | all_batteries | fold_sample_sd |  | weighted_test_nll |  | 0.4042 | exploratory |
| temporal_consistency_shared_risk_neural | all_batteries | fold_sample_sd |  | weighted_test_nll |  | 0.3932 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_bias |  | -3.5743 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_bias |  | 79.8272 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_bias |  | 38.5625 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_bias |  | 48.3685 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_bias |  | 47.6559 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 10.5191 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 8.7616 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 46.2583 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 43.1863 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_bias |  | 43.8658 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_mae |  | 15.1008 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_mae |  | 79.8596 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_mae |  | 40.5021 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_mae |  | 50.5834 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | event_landmark_expected_rul_mae |  | 50.0001 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 6.7772 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 8.7444 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 45.3636 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 41.0650 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_expected_rul_mae |  | 41.6697 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_median_rul_bias |  | -9.0690 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_median_rul_bias |  | 78.1967 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_bias |  | 35.1383 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_bias |  | 50.9930 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_bias |  | 50.0168 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_bias |  | 8.2038 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_bias |  | 47.1932 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_bias |  | 60.9937 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_bias |  | 65.6537 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_bias |  | 66.2885 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_median_rul_mae |  | 14.5671 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | event_landmark_median_rul_mae |  | 79.2634 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_mae |  | 42.1553 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_mae |  | 59.4476 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | event_landmark_median_rul_mae |  | 58.4714 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_mae |  | 7.8612 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_mae |  | 46.1269 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_mae |  | 58.7788 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_mae |  | 57.0455 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | event_landmark_median_rul_mae |  | 57.9062 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 10.0000 | 0.1884 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 10.0000 | 0.1047 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 10.0000 | 0.1092 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 10.0000 | 0.1057 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 10.0000 | 0.1067 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0411 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0238 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0511 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0402 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 10.0000 | 0.0409 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 20.0000 | 0.3083 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 20.0000 | 0.1912 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 20.0000 | 0.1925 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 20.0000 | 0.1683 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 20.0000 | 0.1655 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0899 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0484 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.0813 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.1041 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 20.0000 | 0.1077 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 50.0000 | 0.3753 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 50.0000 | 0.2662 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 50.0000 | 0.2766 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 50.0000 | 0.2242 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 50.0000 | 0.2249 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.0326 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.0088 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1739 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1798 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 50.0000 | 0.1791 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 100.0000 | 0.1882 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 100.0000 | 0.2286 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 100.0000 | 0.2547 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 100.0000 | 0.1989 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 100.0000 | 0.1993 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.1380 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.0284 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.2177 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.1566 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 100.0000 | 0.1570 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 200.0000 | 0.0000 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_mean |  | known_status_brier_score | 200.0000 | 0.1598 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 200.0000 | 0.0592 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 200.0000 | 0.1196 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_mean |  | known_status_brier_score | 200.0000 | 0.1186 | exploratory |
| linear_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.0000 | exploratory |
| nonparametric_discrete_hazard | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.0610 | exploratory |
| previous_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1284 | exploratory |
| shared_risk_selected_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1378 | exploratory |
| temporal_consistency_shared_risk_neural | excluding_software_crash | fold_sample_sd |  | known_status_brier_score | 200.0000 | 0.1387 | exploratory |

## Scalar-risk temporal diagnostics

| pair_group | pair_count | scalar_risk_increase_fraction |
| --- | --- | --- |
| all_adjacent_event_battery_pairs | 106 | 0.5849 |
| degradation_eligible_event_battery_pairs | 80 | 0.7125 |
| censored_battery_pairs | 262 | 0.5153 |

### Per-battery violation counts and magnitudes

| battery_id | event_observed | pair_count | risk_increase_fraction | temporal_violation_count | temporal_violation_magnitude |
| --- | --- | --- | --- | --- | --- |
| B0005 | True | 16 | 0.9375 | 1 | 0.2080 |
| B0006 | True | 9 | 0.7778 | 2 | 0.1123 |
| B0007 | True | 20 | 0.6500 | 7 | 0.5504 |
| B0018 | True | 12 | 0.9167 | 1 | 0.0575 |
| B0025 | False | 5 | 0.8000 | 1 | 0.0366 |
| B0026 | False | 4 | 0.7500 | 1 | 0.1665 |
| B0027 | False | 3 | 0.6667 | 1 | 0.0206 |
| B0028 | False | 5 | 0.8000 | 1 | 0.0466 |
| B0029 | False | 7 | 1.0000 | 0 | 0.0000 |
| B0030 | False | 7 | 0.4286 | 4 | 0.2731 |
| B0031 | False | 7 | 0.4286 | 4 | 0.1230 |
| B0032 | False | 7 | 0.2857 | 5 | 0.4058 |
| B0033 | False | 27 | 0.6667 | 9 | 1.6415 |
| B0034 | False | 23 | 0.5652 | 10 | 3.4585 |
| B0036 | False | 28 | 0.6071 | 11 | 0.5551 |
| B0038 | False | 6 | 0.6667 | 2 | 0.0816 |
| B0040 | False | 6 | 0.3333 | 4 | 0.1995 |
| B0045 | True | 3 | 0.3333 | 2 | 2.4032 |
| B0046 | True | 6 | 0.6667 | 2 | 0.6670 |
| B0047 | True | 5 | 0.8000 | 1 | 0.3120 |
| B0048 | True | 7 | 0.1429 | 6 | 0.3542 |
| B0049 | True | 1 | 1.0000 | 0 | 0.0000 |
| B0051 | True | 1 | 0.0000 | 1 | 2.1833 |
| B0053 | False | 8 | 0.3750 | 5 | 0.6337 |
| B0054 | False | 13 | 0.7692 | 3 | 0.8676 |
| B0055 | False | 12 | 0.7500 | 3 | 1.3495 |
| B0056 | False | 10 | 0.1000 | 9 | 1.9180 |

## Predicted-EOL stability

| model | mean_expected_eol_std | mean_expected_eol_range | mean_median_eol_std | mean_median_eol_range |
| --- | --- | --- | --- | --- |
| Temporal-consistency shared-risk | 23.4922 | 78.3797 | 31.2061 | 96.0000 |
| Original shared-risk | 23.4506 | 78.5763 | 30.1025 | 93.5926 |
| Previous selected neural | 25.3716 | 78.3058 | 28.7922 | 90.4444 |

## Median-RUL saturation

| model | median_rul_200_cycle_saturation |
| --- | --- |
| Temporal-consistency shared-risk | 0.2989 |
| Original shared-risk | 0.3043 |
| Previous selected neural | 0.1495 |
| Linear hazard baseline | 0.0000 |
| Nonparametric baseline | 0.1793 |

## B0045/B0051 post-hoc results

| model | battery_id | event_observed | expected_rul_mae | expected_rul_bias | median_rul_mae | median_rul_bias | predicted_eol_expected_range | predicted_eol_median_range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Temporal-consistency shared-risk | B0045 | True | 15.2262 | 13.2929 | 11.7500 | 8.7500 | 31.1266 | 30.0000 |
| Temporal-consistency shared-risk | B0051 | True | 87.8016 | 87.8016 | 103.3333 | 103.3333 | 109.9644 | 186.0000 |
| Original shared-risk | B0045 | True | 17.2857 | 15.9991 | 14.2500 | 11.2500 | 32.3492 | 30.0000 |
| Original shared-risk | B0051 | True | 79.4375 | 79.4375 | 66.6667 | 66.6667 | 104.2029 | 96.0000 |
| Previous selected neural | B0045 | True | 120.6386 | 120.0829 | 146.7500 | 143.7500 | 172.1044 | 204.0000 |
| Previous selected neural | B0051 | True | 143.3258 | 143.3258 | 133.3333 | 133.3333 | 161.4520 | 196.0000 |

Predicted-EOL stability and B0045/B0051 are post-hoc diagnostics only; censored follow-up is not treated as actual RUL.

## Conclusion

Temporal regularization was selected in 3 of 5 folds, but it did not improve aggregate outer-test NLL or RUL MAE. Predicted-EOL stability was effectively unchanged, and median-RUL saturation improved only marginally. This temporal-consistency experiment is therefore an exploratory negative result.

The original shared-risk discrete-time neural survival model remains the selected neural model; this decision does not replace the neural network with the linear baseline. No additional architecture or regularization tuning should use these same outer-test folds. The next engineering step is a deterministic inference bundle.

![Validation NLL](images/ml_temporal_consistency_survival/validation_nll_by_lambda_and_fold.png)

![Selected lambda](images/ml_temporal_consistency_survival/selected_lambda_by_fold.png)

![Test NLL](images/ml_temporal_consistency_survival/test_nll_comparison.png)

![Risk trajectories](images/ml_temporal_consistency_survival/scalar_risk_trajectories_event_batteries.png)
