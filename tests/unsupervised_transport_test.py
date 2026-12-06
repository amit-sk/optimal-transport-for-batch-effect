import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import variance_tests
from tests.optimal_transport_test import OptimalTransportTest

class UnsupervisedTransportTest(OptimalTransportTest):
    def __init__(self, *, should_run_pcoa=False, should_show_pcoa=False, should_test_signal_retention=False, **kwargs):
        risk_data = pd.read_csv("risk_data.csv")
        mucosalibd_data = pd.read_csv("mucosalibd_data.csv")

        super().__init__(source_dataset=mucosalibd_data, target_dataset=risk_data, should_run_pcoa=should_run_pcoa,
                         should_show_pcoa=should_show_pcoa, should_test_signal_retention=should_test_signal_retention,
                         source_dataset_name='mucosalibd', target_dataset_name='risk', **kwargs)

    def show_variance_post_transport(self):
        super().show_variance_post_transport()
        # debug
        # if self.should_run_pcoa:
        #     self._observe_coupling_matrix()

    def _observe_coupling_matrix(self):
        """
        debug function, copy pasted with numerical constants fit for data
        """
        print("\nObserving coupling matrix...")

        values, counts = np.unique(self.coupling * 132, return_counts=True)  # sum of columns will be 1, sum of all columns will be 132

        # remove zero
        indexes = np.where(values == 0)
        values = np.delete(values, indexes)
        counts = np.delete(counts, indexes)

        plt.bar(values, counts, width=1/132)
        plt.bar(values, counts, width=1/200)
        plt.bar(values, counts, width=1/2000, color='black')
        plt.yticks(np.arange(0, max(counts)+1, min(counts)))
        plt.xticks(np.arange(0, max(values)+0.01, 0.005))
        plt.title("Histogram of coupling matrix values (non-zero only)")
        plt.show()

        variance_tests.Draw.heatmap(self.coupling, self.target_dataset['sample_id'], self.source_dataset['sample_id'], cmap='Blues')

        # show spread - how many *unique* values in distribution
        # TODO: might be more informative to show number of non-zero values.
        coupling = pd.DataFrame(self.coupling)
        spread_of_src = coupling.nunique(axis=0)
        plt.hist(spread_of_src, bins=12)
        plt.title(f"Spread of each sample in src dataset ({self.source_dataset_name}) in coupling matrix")
        plt.show()

        spread_of_src = coupling.nunique(axis=1)
        plt.hist(spread_of_src, bins=12)
        plt.title(f"Spread of each sample in target dataset ({self.target_dataset_name}) in coupling matrix")
        plt.show()

