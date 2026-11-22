import os
import json
import torch
from torch.utils.data import Dataset
from typing import Dict, List
from feature_extraction.misc_utils import hg19_chromsize

class GenomicFeatures(Dataset):
    
    def __init__(self, enh_datasets, pro_datasets, feats_config: Dict[str, str], feats_order: List[str], cell, enh_seq_len: int=3000, pro_seq_len: int=2500, bin_size: int=500):
        self.enh_datasets = enh_datasets
        self.pro_datasets = pro_datasets
        self.cell = cell

        self.enh_seq_len = int(enh_seq_len)
        self.pro_seq_len = int(pro_seq_len)
        self.bin_size = int(bin_size)

        self.feats_order = list(feats_order)
        self.num_feats = len(feats_order)
        with open(feats_config, "r") as f:
            self.feats_config = json.load(f)
        self.chrom_bins = {
            chrom: (length // bin_size) for chrom, length in hg19_chromsize.items()
        }

        self.samples = []
        self.feats = {}

        location = self.feats_config.pop("_location", None) or os.path.dirname(os.path.abspath(feats_config))
        for assays in self.feats_config.values():
            for assay, fn in assays.items():
                assays[assay] = os.path.join(location, fn)

        self.load_datasets()

    def _compute_bins(self, start: str, end: str, seq_len: int, chrom: str):
        coord = (int(float(start)) + int(float(end))) // 2
        half = seq_len // 2
        start_bin = max(0, (coord - half) // self.bin_size)
        end_bin = min(self.chrom_bins[chrom], (coord + half) // self.bin_size)
        return start_bin, end_bin

    def load_datasets(self):
        with open(self.enh_datasets, "r") as file1, open(self.pro_datasets, "r") as file2:
            for row1, row2 in zip(file1, file2):
                row1 = row1.strip().split("\t")
                row2 = row2.strip().split("\t")

                label, enh_chrom, enh_start, enh_end = row1[0], row1[1], row1[2], row1[3]
                pro_chrom, pro_start, pro_end = row2[1], row2[2], row2[3]
                cell = row1[-1] if "all" in self.enh_datasets else self.cell

                enh_start_bin, enh_end_bin = self._compute_bins(enh_start, enh_end, self.enh_seq_len, enh_chrom)
                pro_start_bin, pro_end_bin = self._compute_bins(pro_start, pro_end, self.pro_seq_len, pro_chrom)

                self.samples.append((
                    enh_start_bin, enh_end_bin,
                    pro_start_bin, pro_end_bin,
                    enh_chrom, pro_chrom,
                    cell, int(label),
                ))

                if cell not in self.feats:
                    self.feats[cell] = {
                        feat: torch.load(self.feats_config[cell][feat])
                        for feat in self.feats_order
                    }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enh_start_bin, enh_end_bin, pro_start_bin, pro_end_bin, enh_chrom, pro_chrom, cell, _ = self.samples[idx]
        enh_ar = torch.cat(
            [self.feats[cell][feat][enh_chrom][enh_start_bin:enh_end_bin].reshape(-1) for feat in self.feats_order],
            dim=0,
        )
        pro_ar = torch.cat(
            [self.feats[cell][feat][pro_chrom][pro_start_bin:pro_end_bin].reshape(-1) for feat in self.feats_order],
            dim=0,
        )
        return torch.cat((enh_ar, pro_ar), dim=0)
    