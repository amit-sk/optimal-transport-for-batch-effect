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
        risk_data_1, risk_data_2 = data_utils.split_dataset(risk_data, seed=data_utils.PROJECT_SEED)
        risk_data_1_noisy = data_utils.simulate_batch_effect(risk_data_1)

        OptimalTransportTest.__init__(self, source_dataset=risk_data_1_noisy, target_dataset=risk_data_2,
                                      should_run_pcoa=should_run_pcoa, should_show_pcoa=should_show_pcoa,
                                      should_test_signal_retention=should_test_signal_retention, **kwargs)

