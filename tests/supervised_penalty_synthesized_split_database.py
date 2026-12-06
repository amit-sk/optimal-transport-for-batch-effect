import pandas as pd

import data_utils
from tests.optimal_transport_test import OptimalTransportTest
from tests.supervised_penalty_for_opposite_phenotype_test import SupervisedPenaltyForOppositePhenotypeTests

class SupervisedPenaltySynthesizedSplitDatabase(SupervisedPenaltyForOppositePhenotypeTests):
    def __init__(self, alpha_values=None, should_run_pcoa=False, should_show_pcoa=False, should_test_signal_retention=False, **kwargs):
        risk_data = pd.read_csv("risk_data.csv")
        risk_data_1, risk_data_2 = data_utils.split_dataset(risk_data, seed=data_utils.PROJECT_SEED)
        risk_data_1_noisy = data_utils.simulate_batch_effect(risk_data_1)
        
        self.original_target_dataset = risk_data_2.copy()
        self.original_source_dataset = risk_data_1_noisy.copy()

        self.alpha_values = alpha_values.copy() if alpha_values is not None else [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1, 10, 100]

        OptimalTransportTest.__init__(self, source_dataset=self.original_source_dataset, target_dataset=self.original_target_dataset, should_run_pcoa=should_run_pcoa,
                                      should_show_pcoa=should_show_pcoa, should_test_signal_retention=should_test_signal_retention, **kwargs)