I relied on canonical lineage markers, with shared T-cell, immunoglobulin, and myeloid evidence paired with markers that distinguish the types within each lineage. I weighted more specific markers more heavily and used modest negative weights for conflicting signatures.

```json
{
  "units": [
    {
      "name": "shared_T",
      "bias": -0.3,
      "genes": {"CD3D": 0.15, "CD3E": 0.15, "CD3G": 0.15, "TRAC": 0.15, "TRBC1": 0.15, "TRBC2": 0.15, "CD247": 0.15, "CD2": 0.12, "CD5": 0.12, "CD7": 0.12, "LCK": 0.1, "LAT": 0.1, "IL2RG": 0.1},
      "out": {"CD4T": 1.0, "CD8T": 1.0}
    },
    {
      "name": "CD4_helper_signature",
      "bias": -0.25,
      "genes": {"IL7R": 0.25, "TCF7": 0.25, "LEF1": 0.25, "CCR7": 0.25, "SELL": 0.2, "LTB": 0.15, "KLRB1": 0.15, "FOXP1": 0.12, "RGS1": 0.1, "RGS2": 0.1, "AQP3": 0.1, "GIMAP7": 0.1, "GIMAP4": 0.08, "GIMAP5": 0.08, "IL32": 0.08, "CD8A": -0.2, "CD8B": -0.2, "GNLY": -0.1, "FGFBP2": -0.1, "NKG7": -0.08},
      "out": {"CD4T": 1.0}
    },
    {
      "name": "CD8_cytotoxic_T_signature",
      "bias": -0.25,
      "genes": {"CD8A": 0.4, "CD8B": 0.4, "CCL5": 0.2, "GZMK": 0.25, "GZMH": 0.15, "GZMA": 0.15, "PRF1": 0.15, "NKG7": 0.12, "CST7": 0.15, "CCL4": 0.12, "CCL4L2": 0.12, "FGFBP2": 0.1, "CD27": 0.1, "IL7R": -0.15, "TCF7": -0.12, "LEF1": -0.12, "CCR7": -0.1},
      "out": {"CD8T": 1.0}
    },
    {
      "name": "NK_signature",
      "bias": -0.3,
      "genes": {"GNLY": 0.22, "NKG7": 0.2, "KLRD1": 0.25, "KLRK1": 0.2, "KLRC1": 0.2, "KLRC2": 0.2, "KLRF1": 0.2, "NCR3": 0.2, "S1PR5": 0.2, "FGFBP2": 0.22, "XCL1": 0.15, "XCL2": 0.15, "GZMB": 0.15, "PRF1": 0.12, "FCGR3A": 0.12, "GZMH": 0.12, "CD3D": -0.22, "CD3E": -0.22, "CD3G": -0.2, "TRAC": -0.22, "TRBC1": -0.2, "TRBC2": -0.2, "CD247": -0.12, "CD2": -0.08},
      "out": {"NK": 1.0}
    },
    {
      "name": "B_plasma_immunoglobulin",
      "bias": -0.2,
      "genes": {"IGKC": 0.1, "IGLC1": 0.1, "IGLC2": 0.1, "IGLC3": 0.1, "IGHM": 0.1, "IGHA1": 0.1, "IGHA2": 0.1, "IGHG1": 0.1, "IGHG2": 0.1, "IGHG3": 0.1, "IGHG4": 0.1, "IGKV3-20": 0.08, "IGKV4-1": 0.08, "IGLV2-14": 0.08, "IGHD": 0.08},
      "out": {"B": 1.0, "Plasma": 1.0}
    },
    {
      "name": "B_cell_signature",
      "bias": -0.35,
      "genes": {"MS4A1": 0.25, "CD79A": 0.25, "CD79B": 0.25, "CD19": 0.25, "CD22": 0.22, "BANK1": 0.2, "BLK": 0.18, "TCL1A": 0.18, "CD72": 0.18, "FCRLA": 0.16, "POU2AF1": 0.15, "CD37": 0.12, "IGHM": 0.08, "IGHD": 0.1, "JCHAIN": -0.3, "MZB1": -0.25, "XBP1": -0.18, "PRDM1": -0.22, "TNFRSF17": -0.25, "SDC1": -0.2},
      "out": {"B": 1.0}
    },
    {
      "name": "plasma_signature",
      "bias": -0.35,
      "genes": {"JCHAIN": 0.4, "MZB1": 0.35, "XBP1": 0.25, "PRDM1": 0.3, "TNFRSF17": 0.3, "SDC1": 0.3, "DERL3": 0.25, "FKBP11": 0.25, "TXNDC5": 0.2, "SDF2L1": 0.15, "IGHA1": 0.1, "IGHA2": 0.1, "IGHG1": 0.08, "IGHG2": 0.08, "MS4A1": -0.18, "CD79A": -0.12, "CD79B": -0.12, "BANK1": -0.12, "TCL1A": -0.1},
      "out": {"Plasma": 1.0}
    },
    {
      "name": "shared_myeloid",
      "bias": -0.25,
      "genes": {"LYZ": 0.15, "TYROBP": 0.12, "FCER1G": 0.12, "CTSS": 0.12, "LST1": 0.12, "AIF1": 0.1, "LCP1": 0.1, "CYBA": 0.08, "COTL1": 0.08, "LAPTM5": 0.08, "CD53": 0.08, "CTSD": 0.08, "CTSC": 0.08},
      "out": {"Monocyte": 1.0, "Macrophage": 1.0, "DC": 1.0}
    },
    {
      "name": "monocyte_signature",
      "bias": -0.3,
      "genes": {"FCN1": 0.3, "S100A8": 0.28, "S100A9": 0.28, "S100A12": 0.2, "CD14": 0.25, "VCAN": 0.2, "FCGR3A": 0.15, "MS4A7": 0.12, "MNDA": 0.12, "FPR1": 0.15, "TREM1": 0.12, "LILRB2": 0.1, "SLC11A1": 0.12, "IL1B": 0.1, "CXCL8": 0.08, "C1QA": -0.18, "C1QB": -0.18, "C1QC": -0.18, "APOC1": -0.1, "MRC1": -0.15, "VSIG4": -0.15, "CD1C": -0.15, "CLEC10A": -0.15},
      "out": {"Monocyte": 1.0}
    },
    {
      "name": "macrophage_signature",
      "bias": -0.3,
      "genes": {"C1QA": 0.3, "C1QB": 0.3, "C1QC": 0.3, "APOC1": 0.22, "APOE": 0.18, "CD68": 0.2, "MRC1": 0.2, "VSIG4": 0.2, "MARCO": 0.18, "CD163": 0.18, "GPNMB": 0.15, "SPP1": 0.12, "MSR1": 0.15, "LGMN": 0.15, "APOC2": 0.1, "FCN1": -0.12, "S100A8": -0.15, "S100A9": -0.15, "CD14": -0.1, "CD1C": -0.08, "CLEC10A": -0.08},
      "out": {"Macrophage": 1.0}
    },
    {
      "name": "dendritic_cell_signature",
      "bias": -0.3,
      "genes": {"CD1C": 0.35, "CLEC10A": 0.35, "DNASE1L3": 0.3, "LAMP3": 0.25, "FCER2": 0.18, "CLEC2B": 0.15, "ITGAX": 0.15, "CIITA": 0.15, "CD83": 0.1, "GPR183": 0.1, "HLA-DRA": 0.1, "HLA-DRB1": 0.1, "HLA-DPA1": 0.1, "HLA-DPB1": 0.1, "HLA-DQA1": 0.1, "HLA-DQB1": 0.1, "HLA-DMA": 0.08, "HLA-DMB": 0.08, "MS4A1": -0.12, "CD79A": -0.12, "CD19": -0.12, "BANK1": -0.1, "C1QA": -0.08, "C1QB": -0.08, "C1QC": -0.08, "S100A8": -0.08, "S100A9": -0.08, "FCN1": -0.08},
      "out": {"DC": 1.0}
    }
  ],
  "type_bias": {
    "B": 0.0,
    "Plasma": 0.0,
    "CD4T": 0.0,
    "CD8T": 0.0,
    "NK": 0.0,
    "Monocyte": 0.0,
    "Macrophage": 0.0,
    "DC": 0.0
  }
}
```