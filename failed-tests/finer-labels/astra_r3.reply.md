I relied on established immune-lineage markers, subtype-associated gene programs, and contrasts between naive, resident, cytotoxic, regulatory, and secretory states. Paired ReLU units bound broad lineage signals; other units reward marker combinations and penalize competing identities. These are biologically informed, untrained weights—not empirically calibrated predictions.

```json
{
  "units": [
    {
      "name": "01_T_lineage",
      "bias": 0,
      "genes": {"CD3D": 1.1, "CD3E": 1.1, "TRAC": 1, "TRBC1": 0.7, "TRBC2": 0.7, "CD3G": 1, "CD2": 0.4, "LCK": 0.35, "BCL11B": 0.6, "TRAT1": 0.6, "SKAP1": 0.35},
      "out": {"Trm_Th1/Th17": 2, "Trm_gut_CD8": 2, "Trm/em_CD8": 2, "Tregs": 2, "Teffector/EM_CD4": 2, "Tem/emra_CD8": 2, "Tfh": 2, "Tnaive/CM_CD4": 2, "Tnaive/CM_CD8": 2, "Tnaive/CM_CD4_activated": 2, "NK_CD16+": -1.5, "NK_CD56bright_CD16-": -1.5, "DC2": -0.6, "Classical monocytes": -0.6, "Nonclassical monocytes": -0.6, "Memory B cells": -0.5, "Naive B cells": -0.5, "ABCs": -0.5}
    },
    {
      "name": "02_T_lineage_cap",
      "bias": -4,
      "genes": {"CD3D": 1.1, "CD3E": 1.1, "TRAC": 1, "TRBC1": 0.7, "TRBC2": 0.7, "CD3G": 1, "CD2": 0.4, "LCK": 0.35, "BCL11B": 0.6, "TRAT1": 0.6, "SKAP1": 0.35},
      "out": {"Trm_Th1/Th17": -2, "Trm_gut_CD8": -2, "Trm/em_CD8": -2, "Tregs": -2, "Teffector/EM_CD4": -2, "Tem/emra_CD8": -2, "Tfh": -2, "Tnaive/CM_CD4": -2, "Tnaive/CM_CD8": -2, "Tnaive/CM_CD4_activated": -2, "NK_CD16+": 1.5, "NK_CD56bright_CD16-": 1.5, "DC2": 0.6, "Classical monocytes": 0.6, "Nonclassical monocytes": 0.6, "Memory B cells": 0.5, "Naive B cells": 0.5, "ABCs": 0.5}
    },
    {
      "name": "03_B_lineage",
      "bias": 0,
      "genes": {"CD79A": 1.4, "CD79B": 1.2, "MS4A1": 1.6, "CD19": 1, "CD22": 0.9, "BANK1": 0.8, "CD72": 0.6, "BLK": 0.6, "FCMR": 0.5},
      "out": {"Memory B cells": 2.1, "Naive B cells": 2.1, "ABCs": 2.1, "Plasma cells": 0.6, "Plasmablasts": 0.6, "Trm_Th1/Th17": -0.7, "Trm_gut_CD8": -0.7, "Trm/em_CD8": -0.7, "Tregs": -0.7, "Teffector/EM_CD4": -0.7, "Tem/emra_CD8": -0.7, "Tfh": -0.7, "Tnaive/CM_CD4": -0.7, "Tnaive/CM_CD8": -0.7, "Tnaive/CM_CD4_activated": -0.7, "NK_CD16+": -0.8, "NK_CD56bright_CD16-": -0.8, "DC2": -0.7, "Classical monocytes": -0.5, "Nonclassical monocytes": -0.5}
    },
    {
      "name": "04_B_lineage_cap",
      "bias": -4,
      "genes": {"CD79A": 1.4, "CD79B": 1.2, "MS4A1": 1.6, "CD19": 1, "CD22": 0.9, "BANK1": 0.8, "CD72": 0.6, "BLK": 0.6, "FCMR": 0.5},
      "out": {"Memory B cells": -2.1, "Naive B cells": -2.1, "ABCs": -2.1, "Plasma cells": -0.6, "Plasmablasts": -0.6, "Trm_Th1/Th17": 0.7, "Trm_gut_CD8": 0.7, "Trm/em_CD8": 0.7, "Tregs": 0.7, "Teffector/EM_CD4": 0.7, "Tem/emra_CD8": 0.7, "Tfh": 0.7, "Tnaive/CM_CD4": 0.7, "Tnaive/CM_CD8": 0.7, "Tnaive/CM_CD4_activated": 0.7, "NK_CD16+": 0.8, "NK_CD56bright_CD16-": 0.8, "DC2": 0.7, "Classical monocytes": 0.5, "Nonclassical monocytes": 0.5}
    },
    {
      "name": "05_antibody_secretory_lineage",
      "bias": -0.8,
      "genes": {"MZB1": 1.5, "JCHAIN": 1.3, "DERL3": 1.4, "XBP1": 0.7, "FKBP11": 0.8, "TNFRSF17": 1.2, "SDC1": 0.8, "PRDM1": 0.5, "ELL2": 0.8, "IGHA1": 0.3, "IGHA2": 0.3, "IGHG1": 0.25, "IGHG2": 0.25, "IGHG3": 0.25},
      "out": {"Plasma cells": 2.5, "Plasmablasts": 2.5, "Memory B cells": -1, "Naive B cells": -1, "ABCs": -1, "Trm_Th1/Th17": -0.9, "Trm_gut_CD8": -0.9, "Trm/em_CD8": -0.9, "Tregs": -0.9, "Teffector/EM_CD4": -0.9, "Tem/emra_CD8": -0.9, "Tfh": -0.9, "Tnaive/CM_CD4": -0.9, "Tnaive/CM_CD8": -0.9, "Tnaive/CM_CD4_activated": -0.9, "NK_CD16+": -0.9, "NK_CD56bright_CD16-": -0.9, "DC2": -0.6, "Classical monocytes": -0.6, "Nonclassical monocytes": -0.6, "Erythrophagocytic macrophages": -0.6, "Intermediate macrophages": -0.6, "Alveolar macrophages": -0.6}
    },
    {
      "name": "06_antibody_secretory_cap",
      "bias": -4.8,
      "genes": {"MZB1": 1.5, "JCHAIN": 1.3, "DERL3": 1.4, "XBP1": 0.7, "FKBP11": 0.8, "TNFRSF17": 1.2, "SDC1": 0.8, "PRDM1": 0.5, "ELL2": 0.8, "IGHA1": 0.3, "IGHA2": 0.3, "IGHG1": 0.25, "IGHG2": 0.25, "IGHG3": 0.25},
      "out": {"Plasma cells": -2.5, "Plasmablasts": -2.5, "Memory B cells": 1, "Naive B cells": 1, "ABCs": 1, "Trm_Th1/Th17": 0.9, "Trm_gut_CD8": 0.9, "Trm/em_CD8": 0.9, "Tregs": 0.9, "Teffector/EM_CD4": 0.9, "Tem/emra_CD8": 0.9, "Tfh": 0.9, "Tnaive/CM_CD4": 0.9, "Tnaive/CM_CD8": 0.9, "Tnaive/CM_CD4_activated": 0.9, "NK_CD16+": 0.9, "NK_CD56bright_CD16-": 0.9, "DC2": 0.6, "Classical monocytes": 0.6, "Nonclassical monocytes": 0.6, "Erythrophagocytic macrophages": 0.6, "Intermediate macrophages": 0.6, "Alveolar macrophages": 0.6}
    },
    {
      "name": "07_myeloid_lineage",
      "bias": 0,
      "genes": {"LYZ": 1, "TYROBP": 1, "FCER1G": 0.9, "CST3": 0.55, "CTSS": 0.6, "AIF1": 0.7, "LST1": 0.65, "LILRB2": 0.65, "MS4A7": 0.8, "CD68": 0.7},
      "out": {"DC2": 1.6, "Classical monocytes": 1.6, "Nonclassical monocytes": 1.6, "Erythrophagocytic macrophages": 1.6, "Intermediate macrophages": 1.6, "Alveolar macrophages": 1.6, "Trm_Th1/Th17": -0.65, "Trm_gut_CD8": -0.65, "Trm/em_CD8": -0.65, "Tregs": -0.65, "Teffector/EM_CD4": -0.65, "Tem/emra_CD8": -0.65, "Tfh": -0.65, "Tnaive/CM_CD4": -0.65, "Tnaive/CM_CD8": -0.65, "Tnaive/CM_CD4_activated": -0.65, "Memory B cells": -0.5, "Naive B cells": -0.5, "ABCs": -0.5, "Plasma cells": -0.6, "Plasmablasts": -0.6}
    },
    {
      "name": "08_myeloid_lineage_cap",
      "bias": -4,
      "genes": {"LYZ": 1, "TYROBP": 1, "FCER1G": 0.9, "CST3": 0.55, "CTSS": 0.6, "AIF1": 0.7, "LST1": 0.65, "LILRB2": 0.65, "MS4A7": 0.8, "CD68": 0.7},
      "out": {"DC2": -1.6, "Classical monocytes": -1.6, "Nonclassical monocytes": -1.6, "Erythrophagocytic macrophages": -1.6, "Intermediate macrophages": -1.6, "Alveolar macrophages": -1.6, "Trm_Th1/Th17": 0.65, "Trm_gut_CD8": 0.65, "Trm/em_CD8": 0.65, "Tregs": 0.65, "Teffector/EM_CD4": 0.65, "Tem/emra_CD8": 0.65, "Tfh": 0.65, "Tnaive/CM_CD4": 0.65, "Tnaive/CM_CD8": 0.65, "Tnaive/CM_CD4_activated": 0.65, "Memory B cells": 0.5, "Naive B cells": 0.5, "ABCs": 0.5, "Plasma cells": 0.6, "Plasmablasts": 0.6}
    },
    {
      "name": "09_macrophage_differentiation",
      "bias": -0.7,
      "genes": {"C1QA": 1.2, "C1QB": 1.2, "C1QC": 1.2, "APOE": 0.7, "APOC1": 0.7, "CD163": 1, "MRC1": 0.9, "MARCO": 1, "MSR1": 0.7, "VSIG4": 1, "LGMN": 0.5, "CTSB": 0.2, "CTSD": 0.2},
      "out": {"Erythrophagocytic macrophages": 1.7, "Intermediate macrophages": 1.7, "Alveolar macrophages": 1.7, "Classical monocytes": -0.8, "Nonclassical monocytes": -0.8, "DC2": -0.5, "NK_CD16+": -0.7, "NK_CD56bright_CD16-": -0.7}
    },
    {
      "name": "10_macrophage_differentiation_cap",
      "bias": -4.7,
      "genes": {"C1QA": 1.2, "C1QB": 1.2, "C1QC": 1.2, "APOE": 0.7, "APOC1": 0.7, "CD163": 1, "MRC1": 0.9, "MARCO": 1, "MSR1": 0.7, "VSIG4": 1, "LGMN": 0.5, "CTSB": 0.2, "CTSD": 0.2},
      "out": {"Erythrophagocytic macrophages": -1.7, "Intermediate macrophages": -1.7, "Alveolar macrophages": -1.7, "Classical monocytes": 0.8, "Nonclassical monocytes": 0.8, "DC2": 0.5, "NK_CD16+": 0.7, "NK_CD56bright_CD16-": 0.7}
    },
    {
      "name": "11_NK_lineage",
      "bias": -0.8,
      "genes": {"GNLY": 0.9, "KLRD1": 0.9, "NKG7": 0.55, "FCER1G": 0.6, "TYROBP": 0.6, "KLRF1": 0.9, "IL2RB": 0.5, "NCR3": 1, "SH2D1B": 0.9, "KIR3DL1": 0.7, "S1PR5": 0.6},
      "out": {"NK_CD16+": 2.1, "NK_CD56bright_CD16-": 2.1, "Tnaive/CM_CD4": -0.8, "Tnaive/CM_CD8": -0.8, "Tnaive/CM_CD4_activated": -0.8, "Tregs": -0.6, "Tfh": -0.6, "Trm_Th1/Th17": -0.4, "Teffector/EM_CD4": -0.25, "Memory B cells": -0.6, "Naive B cells": -0.6, "ABCs": -0.6, "DC2": -0.7, "Classical monocytes": -0.7, "Nonclassical monocytes": -0.7, "Erythrophagocytic macrophages": -0.7, "Intermediate macrophages": -0.7, "Alveolar macrophages": -0.7}
    },
    {
      "name": "12_NK_lineage_cap",
      "bias": -4.3,
      "genes": {"GNLY": 0.9, "KLRD1": 0.9, "NKG7": 0.55, "FCER1G": 0.6, "TYROBP": 0.6, "KLRF1": 0.9, "IL2RB": 0.5, "NCR3": 1, "SH2D1B": 0.9, "KIR3DL1": 0.7, "S1PR5": 0.6},
      "out": {"NK_CD16+": -2.1, "NK_CD56bright_CD16-": -2.1, "Tnaive/CM_CD4": 0.8, "Tnaive/CM_CD8": 0.8, "Tnaive/CM_CD4_activated": 0.8, "Tregs": 0.6, "Tfh": 0.6, "Trm_Th1/Th17": 0.4, "Teffector/EM_CD4": 0.25, "Memory B cells": 0.6, "Naive B cells": 0.6, "ABCs": 0.6, "DC2": 0.7, "Classical monocytes": 0.7, "Nonclassical monocytes": 0.7, "Erythrophagocytic macrophages": 0.7, "Intermediate macrophages": 0.7, "Alveolar macrophages": 0.7}
    },
    {
      "name": "13_CD8_identity",
      "bias": 0,
      "genes": {"CD8A": 1.4, "CD8B": 2.6, "LINC02446": 0.9},
      "out": {"Trm_gut_CD8": 1.4, "Trm/em_CD8": 1.4, "Tem/emra_CD8": 1.4, "Tnaive/CM_CD8": 1.4, "Trm_Th1/Th17": -0.8, "Tregs": -0.8, "Teffector/EM_CD4": -0.8, "Tfh": -0.8, "Tnaive/CM_CD4": -0.8, "Tnaive/CM_CD4_activated": -0.8}
    },
    {
      "name": "14_CD8_identity_cap",
      "bias": -3,
      "genes": {"CD8A": 1.4, "CD8B": 2.6, "LINC02446": 0.9},
      "out": {"Trm_gut_CD8": -1.4, "Trm/em_CD8": -1.4, "Tem/emra_CD8": -1.4, "Tnaive/CM_CD8": -1.4, "Trm_Th1/Th17": 0.8, "Tregs": 0.8, "Teffector/EM_CD4": 0.8, "Tfh": 0.8, "Tnaive/CM_CD4": 0.8, "Tnaive/CM_CD4_activated": 0.8}
    },
    {
      "name": "15_naive_central_memory_T",
      "bias": -0.6,
      "genes": {"TCF7": 1.5, "LEF1": 1.6, "CCR7": 1.4, "SELL": 0.7, "LTB": 0.5, "TXNIP": 0.4, "KLF2": 0.6, "NOSIP": 0.5, "PIK3IP1": 0.7, "BACH2": 0.6, "FOXP1": 0.4, "IL7R": 0.35, "SATB1": 0.45, "GIMAP7": 0.3},
      "out": {"Tnaive/CM_CD4": 1.5, "Tnaive/CM_CD8": 1.5, "Tnaive/CM_CD4_activated": 1.5, "Trm_Th1/Th17": -0.5, "Trm_gut_CD8": -0.5, "Trm/em_CD8": -0.5, "Tem/emra_CD8": -0.7, "Teffector/EM_CD4": -0.4, "Tregs": -0.25, "Tfh": -0.15}
    },
    {
      "name": "16_naive_central_memory_T_cap",
      "bias": -4.6,
      "genes": {"TCF7": 1.5, "LEF1": 1.6, "CCR7": 1.4, "SELL": 0.7, "LTB": 0.5, "TXNIP": 0.4, "KLF2": 0.6, "NOSIP": 0.5, "PIK3IP1": 0.7, "BACH2": 0.6, "FOXP1": 0.4, "IL7R": 0.35, "SATB1": 0.45, "GIMAP7": 0.3},
      "out": {"Tnaive/CM_CD4": -1.5, "Tnaive/CM_CD8": -1.5, "Tnaive/CM_CD4_activated": -1.5, "Trm_Th1/Th17": 0.5, "Trm_gut_CD8": 0.5, "Trm/em_CD8": 0.5, "Tem/emra_CD8": 0.7, "Teffector/EM_CD4": 0.4, "Tregs": 0.25, "Tfh": 0.15}
    },
    {
      "name": "17_memory_T_program",
      "bias": -1,
      "genes": {"IL7R": 1, "S100A4": 0.8, "S100A6": 0.25, "ANXA1": 0.5, "GPR183": 0.6, "AQP3": 0.8, "CD44": 0.4, "IL32": 0.3, "LTB": 0.2},
      "out": {"Teffector/EM_CD4": 0.6, "Trm_Th1/Th17": 0.6, "Tfh": 0.2, "Tregs": 0.15, "Trm/em_CD8": 0.3, "Tnaive/CM_CD4": -0.2, "Tnaive/CM_CD8": -0.2, "Tnaive/CM_CD4_activated": -0.15}
    },
    {
      "name": "18_tissue_residency",
      "bias": -1.2,
      "genes": {"CD69": 1, "RGS1": 0.8, "CXCR4": 0.25, "ZFP36L1": 0.3, "ITGA4": 0.35, "ITGA6": 0.6, "RORA": 0.5, "BHLHE40": 0.6, "ANXA1": 0.3, "NR4A1": 0.2},
      "out": {"Trm_Th1/Th17": 0.8, "Trm/em_CD8": 0.7, "Trm_gut_CD8": 0.7, "Teffector/EM_CD4": -0.15, "Tem/emra_CD8": -0.4, "Tnaive/CM_CD4": -0.3, "Tnaive/CM_CD8": -0.3}
    },
    {
      "name": "19_gut_innate_like_resident_T",
      "bias": -1,
      "genes": {"CD160": 2, "KLRB1": 0.7, "KLRC1": 0.7, "AHR": 0.6, "HOPX": 0.6, "GZMA": 0.35, "CCL5": 0.25, "CD7": 0.25, "ID3": 0.4, "ITGA6": 0.5},
      "out": {"Trm_gut_CD8": 1.2, "Trm/em_CD8": 0.2, "Trm_Th1/Th17": 0.2, "NK_CD56bright_CD16-": 0.1}
    },
    {
      "name": "20_Th1_Th17_resident_program",
      "bias": -0.8,
      "genes": {"KLRB1": 1.6, "RORA": 1.2, "AQP3": 0.9, "CCL20": 1.8, "IL7R": 0.7, "LTB": 0.25, "GPR65": 0.7, "BHLHE40": 0.5, "MAF": 0.4, "IFNG": 0.5, "CCL5": 0.15, "CD8A": -1, "CD8B": -2, "FGFBP2": -1},
      "out": {"Trm_Th1/Th17": 1.3, "Teffector/EM_CD4": 0.15, "Tfh": 0.1}
    },
    {
      "name": "21_resident_helper_coherence",
      "bias": -2.2,
      "genes": {"KLRB1": 1.6, "RORA": 1.4, "CCL20": 1.8, "IL7R": 0.7, "CD69": 0.7, "RGS1": 0.5, "AQP3": 0.6, "GPR65": 0.5, "IFNG": 0.6, "BHLHE40": 0.5, "CD8B": -1.5, "CD8A": -0.6, "TCF7": -0.6, "LEF1": -0.6},
      "out": {"Trm_Th1/Th17": 1.1, "Teffector/EM_CD4": -0.15}
    },
    {
      "name": "22_GZMK_effector_memory",
      "bias": -0.8,
      "genes": {"GZMK": 1.8, "GZMA": 0.6, "CCL5": 0.5, "NKG7": 0.35, "CST7": 0.3, "IL7R": 0.3, "FGFBP2": -0.6, "GZMB": -0.25},
      "out": {"Trm/em_CD8": 1.2, "Teffector/EM_CD4": 0.7, "Tem/emra_CD8": 0.2, "NK_CD56bright_CD16-": 0.4, "Trm_gut_CD8": 0.15, "Trm_Th1/Th17": 0.2, "Tnaive/CM_CD4": -0.5, "Tnaive/CM_CD8": -0.5, "Tnaive/CM_CD4_activated": -0.5}
    },
    {
      "name": "23_terminal_cytotoxic_program",
      "bias": -0.8,
      "genes": {"FGFBP2": 1.6, "GZMH": 1, "GZMB": 0.75, "PRF1": 0.8, "GNLY": 0.55, "NKG7": 0.5, "CCL5": 0.45, "CTSW": 0.4, "CST7": 0.35, "CX3CR1": 0.9, "KLRG1": 0.7, "SPON2": 0.6, "ZEB2": 0.4},
      "out": {"Tem/emra_CD8": 1.4, "NK_CD16+": 0.9, "NK_CD56bright_CD16-": -0.5, "Trm/em_CD8": 0.35, "Trm_gut_CD8": 0.3, "Teffector/EM_CD4": 0.15, "Tnaive/CM_CD4": -0.6, "Tnaive/CM_CD8": -0.6, "Tnaive/CM_CD4_activated": -0.6, "Tfh": -0.4, "Tregs": -0.4, "Trm_Th1/Th17": -0.2}
    },
    {
      "name": "24_terminal_cytotoxic_cap",
      "bias": -4.8,
      "genes": {"FGFBP2": 1.6, "GZMH": 1, "GZMB": 0.75, "PRF1": 0.8, "GNLY": 0.55, "NKG7": 0.5, "CCL5": 0.45, "CTSW": 0.4, "CST7": 0.35, "CX3CR1": 0.9, "KLRG1": 0.7, "SPON2": 0.6, "ZEB2": 0.4},
      "out": {"Tem/emra_CD8": -1.4, "NK_CD16+": -0.9, "NK_CD56bright_CD16-": 0.5, "Trm/em_CD8": -0.35, "Trm_gut_CD8": -0.3, "Teffector/EM_CD4": -0.15, "Tnaive/CM_CD4": 0.6, "Tnaive/CM_CD8": 0.6, "Tnaive/CM_CD4_activated": 0.6, "Tfh": 0.4, "Tregs": 0.4, "Trm_Th1/Th17": 0.2}
    },
    {
      "name": "25_NK_bright_program",
      "bias": -0.5,
      "genes": {"XCL1": 1.8, "XCL2": 1.8, "KLRC1": 0.9, "GZMK": 0.9, "IL2RB": 0.6, "KLRD1": 0.4, "CCL3": 0.3, "CCL4": 0.3, "TCF7": 0.5, "CD7": 0.2, "FCGR3A": -1.5, "FGFBP2": -1.2, "CX3CR1": -0.8, "SPON2": -0.5},
      "out": {"NK_CD56bright_CD16-": 1.4, "NK_CD16+": -0.3}
    },
    {
      "name": "26_NK_bright_coherence",
      "bias": -1.5,
      "genes": {"XCL1": 1.5, "XCL2": 1.5, "KLRC1": 1, "GZMK": 0.8, "IL2RB": 0.7, "TCF7": 0.5, "NKG7": 0.3, "FCER1G": 0.4, "TYROBP": 0.4, "FCGR3A": -1, "FGFBP2": -1, "CD3D": -0.8, "CD3E": -0.8, "TRAC": -0.7},
      "out": {"NK_CD56bright_CD16-": 0.9, "NK_CD16+": -0.15}
    },
    {
      "name": "27_regulatory_T_checkpoints",
      "bias": -0.6,
      "genes": {"CTLA4": 2.6, "TIGIT": 1.5, "TNFRSF18": 2.2, "TNFRSF4": 1.4, "IL32": 0.35, "BATF": 0.5, "MIR155HG": 0.7, "BIRC3": 0.3, "DUSP4": 0.5, "LGALS1": 0.3},
      "out": {"Tregs": 1.5, "Tfh": 0.2, "Tnaive/CM_CD4_activated": 0.05, "Teffector/EM_CD4": -0.15, "Tnaive/CM_CD4": -0.3, "Tnaive/CM_CD8": -0.3}
    },
    {
      "name": "28_regulatory_T_coherence",
      "bias": -1.8,
      "genes": {"CTLA4": 2, "TIGIT": 1.5, "TNFRSF18": 1.8, "TNFRSF4": 1, "BATF": 0.6, "IKZF3": 0.3, "HLA-DRA": 0.15, "IL7R": -0.8, "TCF7": -1, "LEF1": -1, "CCR7": -0.4, "NKG7": -0.5, "FGFBP2": -0.8},
      "out": {"Tregs": 1, "Teffector/EM_CD4": -0.1}
    },
    {
      "name": "29_follicular_helper_program",
      "bias": -0.6,
      "genes": {"CXCR5": 2.8, "MAF": 1.6, "SH2D2A": 0.35, "LTB": 0.25, "POU2AF1": 0.5, "RGS1": 0.45, "IL7R": 0.15, "CD69": 0.2, "CTLA4": 0.5, "TIGIT": 0.35, "BATF": 0.5},
      "out": {"Tfh": 1.5, "Tregs": 0.05}
    },
    {
      "name": "30_follicular_helper_coherence",
      "bias": -2.2,
      "genes": {"MAF": 1.5, "CXCR5": 2.5, "POU2AF1": 0.7, "RGS1": 0.6, "CXCR4": 0.3, "CD3D": 0.6, "CD3E": 0.6, "TRAC": 0.6, "TNFRSF18": -1, "CD8B": -1.5, "FGFBP2": -1},
      "out": {"Tfh": 1.1, "Tregs": -0.2}
    },
    {
      "name": "31_immediate_early_activation",
      "bias": -1.6,
      "genes": {"FOS": 0.7, "FOSB": 0.8, "JUN": 0.5, "JUNB": 0.6, "EGR1": 0.9, "DUSP1": 0.5, "DUSP2": 0.5, "NR4A1": 0.9, "NR4A2": 0.9, "NR4A3": 1, "IER2": 0.5, "IER3": 0.35, "CD69": 0.6, "TNFAIP3": 0.3, "NFKBIA": 0.25},
      "out": {"Tnaive/CM_CD4_activated": 0.8, "Tnaive/CM_CD4": -0.25, "Tnaive/CM_CD8": -0.1}
    },
    {
      "name": "32_activated_naive_helper_context",
      "bias": -2.1,
      "genes": {"TCF7": 0.6, "LEF1": 0.6, "CCR7": 0.6, "IL7R": 0.25, "LTB": 0.2, "NR4A1": 1, "NR4A2": 1, "NR4A3": 1, "EGR1": 0.8, "FOS": 0.6, "FOSB": 0.6, "JUN": 0.3, "JUNB": 0.35, "DUSP1": 0.3, "DUSP2": 0.4, "CD69": 0.6, "IER2": 0.3, "CCL5": -0.7, "NKG7": -0.7, "S100A4": -0.4, "CD8B": -1.2},
      "out": {"Tnaive/CM_CD4_activated": 0.8, "Tnaive/CM_CD4": -0.1}
    },
    {
      "name": "33_quiescent_naive_T",
      "bias": -1.2,
      "genes": {"TXNIP": 0.6, "KLF2": 0.8, "TSC22D3": 0.3, "BTG1": 0.4, "BTG2": 0.3, "LEF1": 0.7, "TCF7": 0.6, "CCR7": 0.6, "NOSIP": 0.4, "SELL": 0.3, "PIK3IP1": 0.6, "NR4A1": -1, "NR4A2": -0.8, "NR4A3": -0.8, "EGR1": -0.7, "CD69": -0.6, "S100A4": -0.3, "GZMK": -0.7},
      "out": {"Tnaive/CM_CD4": 0.6, "Tnaive/CM_CD8": 0.6, "Tnaive/CM_CD4_activated": 0.15}
    },
    {
      "name": "34_naive_B_program",
      "bias": -0.4,
      "genes": {"TCL1A": 2.2, "IGHD": 1.6, "IGHM": 0.8, "FCER2": 1.4, "IL4R": 0.8, "FCMR": 0.5, "VPREB3": 0.7, "BTG1": 0.2, "BACH2": 0.4, "CR2": 0.5},
      "out": {"Naive B cells": 1.5, "Memory B cells": -0.3, "ABCs": -0.4, "Plasma cells": -0.3, "Plasmablasts": -0.3}
    },
    {
      "name": "35_naive_B_program_cap",
      "bias": -4.4,
      "genes": {"TCL1A": 2.2, "IGHD": 1.6, "IGHM": 0.8, "FCER2": 1.4, "IL4R": 0.8, "FCMR": 0.5, "VPREB3": 0.7, "BTG1": 0.2, "BACH2": 0.4, "CR2": 0.5},
      "out": {"Naive B cells": -1.5, "Memory B cells": 0.3, "ABCs": 0.4, "Plasma cells": 0.3, "Plasmablasts": 0.3}
    },
    {
      "name": "36_memory_B_program",
      "bias": -0.5,
      "genes": {"CD27": 1.3, "TNFRSF13C": 0.3, "CD44": 0.4, "CD82": 0.6, "BANK1": 0.4, "GPR183": 0.7, "CD22": 0.4, "FCRL5": 0.7, "IGHG1": 0.9, "IGHG2": 0.9, "IGHG3": 0.9, "IGHG4": 0.9, "IGHA1": 1, "IGHA2": 1, "TCL1A": -1.2, "IGHD": -0.4},
      "out": {"Memory B cells": 1.2, "ABCs": 0.2, "Naive B cells": -0.2}
    },
    {
      "name": "37_switched_nonsecretory_B",
      "bias": -0.8,
      "genes": {"IGHG1": 1, "IGHG2": 1, "IGHG3": 1, "IGHG4": 1, "IGHA1": 1, "IGHA2": 1, "CD79A": 0.5, "MS4A1": 0.6, "CD79B": 0.4, "MZB1": -1.4, "JCHAIN": -1, "DERL3": -1.3, "XBP1": -0.7},
      "out": {"Memory B cells": 1, "ABCs": 0.25}
    },
    {
      "name": "38_atypical_B_program",
      "bias": -0.7,
      "genes": {"ITGAX": 2, "FCRL5": 2.1, "ZEB2": 0.5, "ITGB2": 0.2, "LILRB1": 0.8, "HOPX": 0.7, "FGR": 0.6, "LYN": 0.35, "BATF": 0.5, "DUSP4": 0.5, "CD72": 0.4, "IGHG3": 0.35},
      "out": {"ABCs": 1.5, "Memory B cells": 0.15, "Naive B cells": -0.4}
    },
    {
      "name": "39_atypical_B_coherence",
      "bias": -2.1,
      "genes": {"ITGAX": 1.7, "FCRL5": 1.7, "LILRB1": 0.7, "ZEB2": 0.5, "HOPX": 0.5, "CD79A": 0.8, "MS4A1": 0.8, "CD79B": 0.6, "BANK1": 0.4, "TCL1A": -0.8, "FCER2": -0.6},
      "out": {"ABCs": 1.4, "Naive B cells": -0.15}
    },
    {
      "name": "40_mature_plasma_program",
      "bias": -1.2,
      "genes": {"SDC1": 1.6, "TNFRSF17": 1, "MZB1": 0.6, "JCHAIN": 0.6, "DERL3": 0.8, "CD9": 0.6, "CD63": 0.35, "S100A10": 0.25, "PRDM1": 0.5, "XBP1": 0.4, "IGHA1": 0.5, "IGHA2": 0.5, "ELL2": 0.7, "TENT5C": 0.6, "MS4A1": -0.8, "CD74": -0.5, "HLA-DRA": -0.5, "CD79B": -0.4, "MKI67": -2, "STMN1": -1.2},
      "out": {"Plasma cells": 1.1, "Plasmablasts": 0.1}
    },
    {
      "name": "41_plasmablast_proliferation",
      "bias": -1.6,
      "genes": {"MKI67": 3, "STMN1": 1.5, "HMGB2": 1.2, "TUBA1B": 0.5, "TUBB": 0.5, "HMGN2": 0.5, "UBE2S": 0.9, "CKS2": 1.3, "NASP": 0.7, "DUT": 0.7, "H2AZ1": 0.4, "H2AZ2": 0.4, "HMGA1": 0.4, "CD3D": -0.8, "CD3E": -0.8, "TRAC": -0.8, "LYZ": -0.8, "MS4A1": -0.8},
      "out": {"Plasmablasts": 1.5, "Plasma cells": -0.6}
    },
    {
      "name": "42_plasmablast_biosynthesis",
      "bias": -1.4,
      "genes": {"CD38": 1.3, "IRF4": 1.1, "SEC11C": 0.5, "SSR4": 0.35, "FKBP11": 0.7, "TXNDC5": 0.6, "HSP90B1": 0.4, "HSPA5": 0.4, "PRDX4": 0.5, "SDF2L1": 0.7, "DNAJB9": 0.5, "CRELD2": 0.5, "MANF": 0.4, "CD27": 0.7, "IGHM": 0.4, "SDC1": -0.7, "CD9": -0.4},
      "out": {"Plasmablasts": 0.8, "Plasma cells": 0.25}
    },
    {
      "name": "43_DC2_program",
      "bias": -1,
      "genes": {"CD1C": 3, "CLEC10A": 2.8, "CST3": 0.3, "FCER1G": 0.2, "HLA-DQA1": 0.5, "HLA-DQB1": 0.5, "HLA-DQA2": 0.8, "CD74": 0.4, "HLA-DRA": 0.3, "HLA-DPA1": 0.3, "HLA-DPB1": 0.3, "CD83": 0.5, "IRF4": 0.6, "DNASE1L3": 1.5, "CD302": 0.6, "CLEC7A": 0.6, "PLD3": 0.3, "CD40": 0.5},
      "out": {"DC2": 1.3, "Classical monocytes": -0.2, "Nonclassical monocytes": -0.2, "Intermediate macrophages": -0.1}
    },
    {
      "name": "44_DC_antigen_presentation_context",
      "bias": -1.3,
      "genes": {"CD1C": 1.5, "CLEC10A": 1.5, "HLA-DRA": 0.6, "HLA-DRB1": 0.6, "HLA-DPA1": 0.5, "HLA-DPB1": 0.5, "HLA-DQA1": 0.5, "HLA-DQB1": 0.5, "CD74": 0.6, "HLA-DQA2": 0.5, "CIITA": 0.7, "S100A8": -1, "S100A9": -1, "FCN1": -0.6, "C1QA": -0.6, "C1QB": -0.6, "C1QC": -0.6, "APOC1": -0.5, "MS4A1": -1, "CD79A": -1, "MZB1": -1},
      "out": {"DC2": 1.2, "Classical monocytes": -0.25, "Nonclassical monocytes": -0.25, "Intermediate macrophages": -0.1}
    },
    {
      "name": "45_classical_monocyte_program",
      "bias": -0.5,
      "genes": {"S100A8": 1.5, "S100A9": 1.5, "S100A12": 1.7, "FCN1": 1.5, "VCAN": 1.5, "CD14": 0.8, "LYZ": 0.3, "MNDA": 0.5, "FPR1": 0.7, "CSF3R": 0.7, "MCEMP1": 0.6, "RETN": 0.9, "TREM1": 0.7},
      "out": {"Classical monocytes": 1.5, "Nonclassical monocytes": -0.4, "Intermediate macrophages": 0.15}
    },
    {
      "name": "46_classical_monocyte_cap",
      "bias": -5.5,
      "genes": {"S100A8": 1.5, "S100A9": 1.5, "S100A12": 1.7, "FCN1": 1.5, "VCAN": 1.5, "CD14": 0.8, "LYZ": 0.3, "MNDA": 0.5, "FPR1": 0.7, "CSF3R": 0.7, "MCEMP1": 0.6, "RETN": 0.9, "TREM1": 0.7},
      "out": {"Classical monocytes": -1.5, "Nonclassical monocytes": 0.4, "Intermediate macrophages": -0.15}
    },
    {
      "name": "47_nonclassical_monocyte_program",
      "bias": -1.4,
      "genes": {"FCGR3A": 2, "LST1": 0.7, "MS4A7": 0.8, "LILRB1": 0.6, "IFITM3": 0.5, "NR4A1": 0.4, "RHOC": 0.4, "IFI30": 0.25, "FCER1G": 0.35, "CX3CR1": 1.4, "AIF1": 0.4, "SERPINA1": 0.3, "IFITM2": 0.2, "LILRA5": 0.7, "PECAM1": 0.6, "LGALS3": 0.25, "MTSS1": 0.4, "S100A8": -0.8, "S100A9": -0.6, "C1QA": -0.7, "C1QB": -0.7, "C1QC": -0.7, "APOC1": -0.4, "MARCO": -0.6, "CD163": -0.5},
      "out": {"Nonclassical monocytes": 1.4, "Classical monocytes": -0.3, "Intermediate macrophages": 0.05}
    },
    {
      "name": "48_nonclassical_monocyte_coherence",
      "bias": -1.7,
      "genes": {"FCGR3A": 1.8, "CX3CR1": 1.3, "LST1": 0.7, "MS4A7": 0.7, "IFITM3": 0.5, "LILRB1": 0.4, "SERPINA1": 0.3, "GNLY": -1.5, "NKG7": -0.8, "KLRD1": -1.2, "CD3D": -1, "CD3E": -1, "C1QA": -0.8, "C1QB": -0.8, "S100A8": -1, "S100A9": -1},
      "out": {"Nonclassical monocytes": 1.3, "NK_CD16+": -0.2}
    },
    {
      "name": "49_alveolar_lipid_program",
      "bias": -0.6,
      "genes": {"FABP4": 3, "MARCO": 1.8, "INHBA": 1.2, "NUPR1": 1.1, "CYP27A1": 0.7, "CES1": 0.8, "LPL": 0.8, "CD36": 0.6, "ABCA1": 0.6, "APOC1": 0.3, "APOC2": 0.7, "GPNMB": 0.6, "LGALS3": 0.3, "CCL18": 0.6},
      "out": {"Alveolar macrophages": 1.3, "Erythrophagocytic macrophages": -0.15, "Intermediate macrophages": -0.2}
    },
    {
      "name": "50_alveolar_macrophage_coherence",
      "bias": -1.8,
      "genes": {"FABP4": 3, "MARCO": 2, "INHBA": 1.2, "NUPR1": 0.8, "ALOX5AP": 0.2, "LPL": 0.5, "MSR1": 0.4, "CD5L": 0.3, "MRC1": 0.4, "SLC40A1": -0.8, "HMOX1": -0.6, "VCAN": -0.5, "S100A8": -0.5},
      "out": {"Alveolar macrophages": 1.2, "Intermediate macrophages": -0.1}
    },
    {
      "name": "51_erythrophagocytosis_iron_recycling",
      "bias": -1.5,
      "genes": {"HMOX1": 2.2, "SLC40A1": 2.8, "CD163": 1, "BLVRB": 0.9, "SLC25A37": 1, "HBB": 1.1, "CD5L": 1, "FTL": 0.2, "FTH1": 0.2, "VSIG4": 0.4, "RNASE1": 0.25, "SELENOP": 0.35},
      "out": {"Erythrophagocytic macrophages": 1.4, "Intermediate macrophages": 0.1, "Alveolar macrophages": -0.15}
    },
    {
      "name": "52_erythrophagocytic_coherence",
      "bias": -1.8,
      "genes": {"HMOX1": 1.6, "SLC40A1": 2, "CD163": 1, "BLVRB": 0.7, "HBB": 1.2, "SLC25A37": 0.9, "FTL": 0.3, "FTH1": 0.3, "FABP4": -1.4, "MARCO": -0.6, "S100A8": -0.5, "VCAN": -0.5},
      "out": {"Erythrophagocytic macrophages": 1.2, "Intermediate macrophages": -0.1}
    },
    {
      "name": "53_intermediate_macrophage_program",
      "bias": -1.4,
      "genes": {"C1QA": 0.4, "C1QB": 0.4, "C1QC": 0.4, "MRC1": 0.6, "CD163": 0.5, "APOE": 0.4, "CCL18": 0.6, "STAB1": 0.8, "FGL2": 0.6, "SELENOP": 0.6, "MS4A6A": 0.6, "CEBPB": 0.3, "CTSL": 0.25, "LILRB2": 0.4, "DAB2": 0.7, "GPNMB": 0.5, "CTSB": 0.2, "CTSD": 0.2, "RNASE1": 0.4, "SPP1": 0.8, "FABP4": -1.2, "SLC40A1": -1, "HMOX1": -0.7, "MARCO": -0.5},
      "out": {"Intermediate macrophages": 0.9}
    },
    {
      "name": "54_inflammatory_macrophage_transition",
      "bias": -1.2,
      "genes": {"IL1B": 0.8, "CXCL8": 0.7, "CXCL2": 0.7, "CXCL3": 0.6, "CCL3": 0.4, "CCL4": 0.3, "CCL20": 0.5, "SPP1": 0.6, "C15orf48": 0.7, "PLAUR": 0.6, "OLR1": 0.7, "IL1RN": 0.6, "TNF": 0.3, "BCL2A1": 0.3, "S100A8": -0.3, "S100A9": -0.3},
      "out": {"Intermediate macrophages": 0.65, "Classical monocytes": 0.25, "Alveolar macrophages": 0.1, "DC2": 0.1}
    },
    {
      "name": "55_monocyte_over_macrophage",
      "bias": -0.4,
      "genes": {"FCN1": 1, "VCAN": 1, "CD14": 1, "MNDA": 0.6, "S100A12": 0.7, "FPR1": 0.6, "LILRA5": 0.5, "CSF3R": 0.5, "LILRB2": 0.5, "C1QA": -1, "C1QB": -1, "C1QC": -1, "APOE": -0.6, "MARCO": -0.7, "MRC1": -0.7, "CD163": -0.5},
      "out": {"Classical monocytes": 0.7, "Nonclassical monocytes": 0.5, "DC2": -0.3, "Erythrophagocytic macrophages": -0.6, "Alveolar macrophages": -0.6, "Intermediate macrophages": -0.3}
    },
    {
      "name": "56_complement_rich_tissue_macrophage",
      "bias": -1.2,
      "genes": {"C1QA": 1, "C1QB": 1, "C1QC": 1, "APOE": 0.6, "APOC1": 0.6, "LGMN": 0.4, "MRC1": 0.5, "CTSB": 0.2, "CTSD": 0.2},
      "out": {"Intermediate macrophages": 0.5, "Erythrophagocytic macrophages": 0.25, "Alveolar macrophages": 0.15, "DC2": -0.4, "Nonclassical monocytes": -0.6, "Classical monocytes": -0.6}
    },
    {
      "name": "57_cytotoxic_T_over_NK",
      "bias": -1.2,
      "genes": {"TRAC": 1, "CD3D": 1, "CD3E": 1, "TRBC1": 0.8, "TRBC2": 0.8, "CD8A": 0.7, "CD8B": 1.5, "CCL5": 0.4, "NKG7": 0.3, "FCER1G": -0.9, "TYROBP": -0.9, "SH2D1B": -0.7},
      "out": {"Trm_gut_CD8": 0.6, "Trm/em_CD8": 0.6, "Tem/emra_CD8": 0.6, "Tnaive/CM_CD8": 0.4, "NK_CD16+": -0.7, "NK_CD56bright_CD16-": -0.7}
    },
    {
      "name": "58_CD16_NK_program",
      "bias": -0.6,
      "genes": {"FCGR3A": 2.4, "FGFBP2": 1.4, "CX3CR1": 1.2, "SPON2": 0.8, "S1PR5": 0.9, "KLRF1": 0.6, "GZMB": 0.4, "ZEB2": 0.3, "GNLY": 0.3, "ADGRG1": 0.6, "CD3D": -0.6, "CD3E": -0.6, "TRAC": -0.6, "CD8B": -0.9, "XCL1": -0.6, "XCL2": -0.6},
      "out": {"NK_CD16+": 1.2, "NK_CD56bright_CD16-": -0.5, "Tem/emra_CD8": 0.2}
    },
    {
      "name": "59_CD8_resident_effector_memory",
      "bias": -1.4,
      "genes": {"CD69": 0.8, "RGS1": 0.8, "GZMK": 1.2, "CCL5": 0.6, "GZMA": 0.5, "IL32": 0.3, "CD8A": 0.7, "CD8B": 1, "CD2": 0.2, "CD44": 0.3, "ANXA1": 0.3, "FGFBP2": -1.4, "KLRG1": -0.6, "CX3CR1": -0.6, "CD160": -0.5, "KLRC1": -0.3, "TCF7": -1, "LEF1": -1, "CCR7": -0.6},
      "out": {"Trm/em_CD8": 0.9, "Trm_gut_CD8": 0.05, "Teffector/EM_CD4": 0.1}
    },
    {
      "name": "60_gut_CD8_coherence",
      "bias": -1.7,
      "genes": {"CD160": 2, "KLRB1": 1, "KLRC1": 1.1, "GZMA": 0.6, "HOPX": 0.6, "AHR": 0.8, "CCL5": 0.4, "CD69": 0.5, "CD8A": 0.6, "CD8B": 0.5, "ID3": 0.5, "KLRC2": 0.4, "GZMK": -0.6, "FGFBP2": -0.9, "KLRG1": -0.5, "CCR7": -0.8, "LEF1": -0.8},
      "out": {"Trm_gut_CD8": 1.1, "Trm/em_CD8": -0.1}
    },
    {
      "name": "61_follicular_over_regulatory_helper",
      "bias": -0.7,
      "genes": {"CXCR5": 2, "MAF": 1.2, "POU2AF1": 0.5, "TIGIT": 0.4, "CTLA4": 0.5, "BATF": 0.4, "CD27": 0.3, "RGS1": 0.3, "TNFRSF18": -1.8, "TNFRSF4": -0.7, "KLRB1": -0.8, "RORA": -0.6, "CD8B": -1.2},
      "out": {"Tfh": 1, "Tregs": -0.2, "Trm_Th1/Th17": -0.1}
    },
    {
      "name": "62_CD4_effector_memory_context",
      "bias": -1.2,
      "genes": {"IL7R": 1.2, "S100A4": 1, "ANXA1": 0.6, "GZMK": 0.9, "AQP3": 0.6, "GPR183": 0.5, "LGALS3": 0.25, "CCL5": 0.3, "CD44": 0.4, "LTB": 0.2, "CD8B": -1.8, "CD8A": -0.7, "KLRB1": -0.6, "RORA": -0.4, "TCF7": -0.8, "LEF1": -0.8, "CCR7": -0.5, "CTLA4": -1, "TNFRSF18": -1, "CXCR5": -1, "MAF": -0.6},
      "out": {"Teffector/EM_CD4": 1.1, "Trm_Th1/Th17": 0.1, "Trm/em_CD8": 0.1}
    },
    {
      "name": "63_antigen_experienced_B_activation",
      "bias": -1.3,
      "genes": {"HLA-DRA": 0.3, "HLA-DRB1": 0.3, "CD74": 0.3, "CD83": 0.9, "CD40": 0.8, "REL": 0.4, "RELB": 0.5, "NFKBIA": 0.2, "BIRC3": 0.5, "CD69": 0.4, "FOS": 0.2, "JUNB": 0.2, "MIR155HG": 0.8, "BATF": 0.7, "TCL1A": -0.8, "IGHD": -0.5, "MZB1": -0.8, "JCHAIN": -0.6},
      "out": {"Memory B cells": 0.45, "ABCs": 0.45, "Naive B cells": -0.2}
    },
    {
      "name": "64_regulatory_T_support",
      "bias": -1.4,
      "genes": {"IL32": 0.8, "LGALS1": 0.6, "COTL1": 0.6, "FXYD5": 0.5, "DUSP4": 0.9, "BATF": 0.6, "TIGIT": 1, "TNFRSF18": 1, "CTLA4": 1, "IL7R": -1, "GZMK": -0.8, "NKG7": -0.8, "GNLY": -0.6, "LEF1": -0.5, "TCF7": -0.5},
      "out": {"Tregs": 0.9, "Teffector/EM_CD4": -0.1}
    }
  ],
  "type_bias": {
    "Trm_Th1/Th17": -0.5,
    "Trm_gut_CD8": -1.1,
    "Erythrophagocytic macrophages": -0.6,
    "Trm/em_CD8": -0.8,
    "Memory B cells": 0.35,
    "Tregs": -0.6,
    "Naive B cells": 0,
    "Plasma cells": -0.8,
    "Teffector/EM_CD4": 0.25,
    "Tem/emra_CD8": -0.4,
    "DC2": -0.2,
    "Tfh": -0.9,
    "Tnaive/CM_CD4": 0,
    "Intermediate macrophages": -0.1,
    "Alveolar macrophages": -0.7,
    "NK_CD16+": -0.4,
    "Classical monocytes": -0.2,
    "Nonclassical monocytes": -0.7,
    "Tnaive/CM_CD8": -0.9,
    "ABCs": -1,
    "NK_CD56bright_CD16-": -0.7,
    "Tnaive/CM_CD4_activated": -1.8,
    "Plasmablasts": -0.3
  }
}
```