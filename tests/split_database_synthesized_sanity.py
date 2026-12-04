import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import variance_tests
import data_utils
from tests.optimal_transport_test import OptimalTransportTest
from tests.split_database_sanity_check import SplitDatabaseSanityCheck


class SplitDatabaseSynthesizedSanityCheck(SplitDatabaseSanityCheck):
    def __init__(self, *, should_run_pcoa=False, should_show_pcoa=False, should_test_signal_retention=False, **kwargs):
        """
        Split risk dataset, create simulated technical noise in one half and transport it onto the other half.
        """
        risk_data = pd.read_csv("risk_data.csv")
        self.original_data = risk_data.copy()

        shuffled = risk_data.sample(frac=1.0, random_state=data_utils.PROJECT_SEED)
        risk_data_1, risk_data_2 = np.split(shuffled, 2)

        risk_data_1 = risk_data_1.reset_index(drop=True)
        risk_data_2 = risk_data_2.reset_index(drop=True)

        risk_data_1_noisy = self.simulate_batch_effect(risk_data_1)

        OptimalTransportTest.__init__(self, source_dataset=risk_data_1_noisy, target_dataset=risk_data_2,
                                      should_run_pcoa=should_run_pcoa, should_show_pcoa=should_show_pcoa,
                                      should_test_signal_retention=should_test_signal_retention, **kwargs)

    @staticmethod
    def simulate_batch_effect(data):
        noisy_data = data_utils.create_noisy_data(data, proportion_of_std=0.5)  # random noise to everything
        noisy_data = data_utils.add_technical_bias(noisy_data, sigma=1.5)  # specific bias to some strains
        noisy_data = data_utils.renormalize_data(noisy_data)
        return noisy_data
