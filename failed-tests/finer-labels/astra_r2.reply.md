I relied on canonical lineage markers, subtype-associated expression programs, and opposing markers that help separate related populations. ReLU thresholds encode marker combinations, while broadly expressed housekeeping genes are mostly excluded. All weights are hand-set biological heuristics, without training or validation.

```json
{
  "units": [
    {
      "name": "u01_T_lineage",
      "bias": -0.6,
      "genes": {"CD3D": 1.0, "CD3E": 1.0, "CD3G": 0.65, "TRAC": 1.0, "TRBC1": 0.75, "TRBC2": 0.75, "CD247": 0.3, "LCK": 0.3, "BCL11B": 0.35, "LTB": 0.2},
      "out": {"Trm_Th1/Th17": 2.0, "Trm_gut_CD8": 2.0, "Trm/em_CD8": 2.0, "Tregs": 2.0, "Teffector/EM_CD4": 2.0, "Tem/emra_CD8": 2.0, "Tfh": 2.0, "Tnaive/CM_CD4": 2.0, "Tnaive/CM_CD8": 2.0, "Tnaive/CM_CD4_activated": 2.0}
    },
    {
      "name": "u02_B_lineage",
      "bias": -0.6,
      "genes": {"CD79A": 1.4, "CD79B": 1.1, "MS4A1": 1.5, "CD19": 0.8, "CD22": 0.8, "CD37": 0.2, "BANK1": 0.6, "CD74": 0.2},
      "out": {"Memory B cells": 2.0, "Naive B cells": 2.0, "ABCs": 2.0, "Plasma cells": 0.5, "Plasmablasts": 0.5}
    },
    {
      "name": "u03_antibody_secreting_lineage",
      "bias": -1.0,
      "genes": {"MZB1": 1.5, "JCHAIN": 1.2, "TNFRSF17": 1.4, "DERL3": 1.3, "XBP1": 0.6, "FKBP11": 0.6, "PRDM1": 0.6, "SDC1": 0.8, "ELL2": 0.7},
      "out": {"Plasma cells": 2.3, "Plasmablasts": 2.3, "Memory B cells": -0.6, "Naive B cells": -0.8, "ABCs": -0.6}
    },
    {
      "name": "u04_myeloid_lineage",
      "bias": -0.7,
      "genes": {"LYZ": 1.2, "TYROBP": 1.0, "FCER1G": 0.8, "AIF1": 0.7, "CST3": 0.6, "CTSS": 0.5, "LST1": 0.7, "SPI1": 0.3, "TRAC": -1.0, "CD3D": -1.0, "CD79A": -1.0, "MS4A1": -1.0},
      "out": {"Erythrophagocytic macrophages": 1.8, "Intermediate macrophages": 1.8, "Alveolar macrophages": 1.8, "Classical monocytes": 1.8, "Nonclassical monocytes": 1.8, "DC2": 1.8}
    },
    {
      "name": "u05_NK_lineage",
      "bias": -0.7,
      "genes": {"NKG7": 1.0, "KLRD1": 1.0, "GNLY": 1.2, "PRF1": 0.5, "CST7": 0.4, "TYROBP": 0.7, "FCER1G": 0.6, "TRAC": -1.5, "CD3D": -1.5, "CD3E": -1.0, "LYZ": -1.3, "CD79A": -1.3},
      "out": {"NK_CD16+": 2.4, "NK_CD56bright_CD16-": 2.4}
    },
    {
      "name": "u06_macrophage_complement",
      "bias": -1.2,
      "genes": {"C1QA": 1.0, "C1QB": 1.0, "C1QC": 1.0, "APOE": 0.8, "APOC1": 0.6, "CD68": 0.5, "MRC1": 0.6, "CD163": 0.6, "MSR1": 0.4, "LST1": 0.2},
      "out": {"Erythrophagocytic macrophages": 1.8, "Intermediate macrophages": 1.8, "Alveolar macrophages": 1.8, "Classical monocytes": -0.3, "Nonclassical monocytes": -0.3, "DC2": -0.4}
    },
    {
      "name": "u07_monocytic_program",
      "bias": -0.6,
      "genes": {"FCN1": 1.2, "CD14": 0.8, "S100A8": 0.8, "S100A9": 0.8, "VCAN": 0.8, "MNDA": 0.6, "LILRB2": 0.5, "CSF3R": 0.5, "LYZ": 0.4, "C1QA": -0.8, "C1QB": -0.8, "FABP4": -1.0, "MARCO": -1.0},
      "out": {"Classical monocytes": 1.4, "Nonclassical monocytes": 0.8, "Intermediate macrophages": 0.3}
    },
    {
      "name": "u08_myeloid_antigen_presentation",
      "bias": -0.8,
      "genes": {"HLA-DRA": 0.5, "HLA-DRB1": 0.4, "HLA-DPA1": 0.4, "HLA-DPB1": 0.4, "CD74": 0.5, "HLA-DQA1": 0.3, "HLA-DQB1": 0.3, "HLA-DMA": 0.3, "CIITA": 0.6, "LYZ": 0.2, "CD79A": -1.0, "MS4A1": -1.0, "MZB1": -1.0, "C1QA": -0.6, "C1QB": -0.6},
      "out": {"DC2": 1.4, "Intermediate macrophages": 0.3, "Classical monocytes": -0.2}
    },
    {
      "name": "u09_CD8_identity",
      "bias": -0.1,
      "genes": {"CD8A": 1.2, "CD8B": 1.8, "LINC02446": 0.7, "RUNX3": 0.3},
      "out": {"Trm_gut_CD8": 1.7, "Trm/em_CD8": 1.7, "Tem/emra_CD8": 1.7, "Tnaive/CM_CD8": 1.7, "Trm_Th1/Th17": -0.55, "Tregs": -0.55, "Teffector/EM_CD4": -0.55, "Tfh": -0.55, "Tnaive/CM_CD4": -0.55, "Tnaive/CM_CD4_activated": -0.55}
    },
    {
      "name": "u10_naive_central_memory",
      "bias": -1.0,
      "genes": {"CCR7": 1.4, "TCF7": 1.2, "LEF1": 1.3, "SELL": 0.8, "LTB": 0.5, "NOSIP": 0.4, "PIK3IP1": 0.5, "BACH2": 0.4, "KLF2": 0.3, "TXNIP": 0.25, "IL7R": 0.3, "GIMAP7": 0.25, "CCL5": -0.8, "GZMB": -0.8, "GNLY": -1.0, "GZMK": -0.7, "CD69": -0.4, "S100A4": -0.35},
      "out": {"Tnaive/CM_CD4": 1.3, "Tnaive/CM_CD8": 1.3, "Tnaive/CM_CD4_activated": 1.1, "Tregs": -0.15, "Tfh": -0.15, "Trm_Th1/Th17": -0.3, "Trm_gut_CD8": -0.3, "Trm/em_CD8": -0.3, "Tem/emra_CD8": -0.3, "Teffector/EM_CD4": -0.3}
    },
    {
      "name": "u11_effector_memory_state",
      "bias": -0.7,
      "genes": {"S100A4": 0.7, "S100A6": 0.3, "IL32": 0.4, "CD44": 0.4, "ANXA1": 0.5, "GZMA": 0.5, "CCL5": 0.6, "GZMK": 0.8, "IL7R": 0.3, "CCR7": -0.8, "LEF1": -0.8, "TCF7": -0.7, "SELL": -0.4},
      "out": {"Teffector/EM_CD4": 0.8, "Trm/em_CD8": 0.8, "Trm_Th1/Th17": 0.4, "Trm_gut_CD8": 0.3, "Tem/emra_CD8": 0.3, "Tnaive/CM_CD4": -0.3, "Tnaive/CM_CD8": -0.3, "Tnaive/CM_CD4_activated": -0.3}
    },
    {
      "name": "u12_cytotoxic_program",
      "bias": -1.0,
      "genes": {"CCL5": 1.0, "NKG7": 0.8, "CTSW": 0.5, "GZMA": 0.5, "PRF1": 0.8, "GZMB": 0.8, "GZMH": 0.8, "FGFBP2": 0.9, "GNLY": 0.8, "CST7": 0.5, "CCL4": 0.35},
      "out": {"Tem/emra_CD8": 1.1, "Trm/em_CD8": 0.45, "Trm_gut_CD8": 0.65, "NK_CD16+": 0.7, "NK_CD56bright_CD16-": 0.3, "Teffector/EM_CD4": 0.1, "Trm_Th1/Th17": -0.2, "Tnaive/CM_CD4": -0.5, "Tnaive/CM_CD8": -0.5, "Tnaive/CM_CD4_activated": -0.5, "Tregs": -0.5, "Tfh": -0.5}
    },
    {
      "name": "u13_terminal_cytotoxic",
      "bias": -0.8,
      "genes": {"FGFBP2": 1.7, "GZMH": 1.1, "GNLY": 0.6, "GZMB": 0.7, "PRF1": 0.6, "CX3CR1": 1.1, "KLRG1": 0.6, "ADGRG1": 0.6, "S1PR5": 0.5, "ZEB2": 0.4, "GZMK": -0.7, "IL7R": -0.7, "CD69": -0.35},
      "out": {"Tem/emra_CD8": 1.4, "NK_CD16+": 1.3, "Trm/em_CD8": -0.5, "Trm_gut_CD8": -0.4, "NK_CD56bright_CD16-": -0.9, "Tnaive/CM_CD8": -0.5}
    },
    {
      "name": "u14_GZMK_memory",
      "bias": -0.4,
      "genes": {"GZMK": 2.0, "CCL5": 0.4, "IL7R": 0.4, "GZMA": 0.4, "CD27": 0.2, "FGFBP2": -1.2, "GZMB": -0.6, "GNLY": -0.6},
      "out": {"Trm/em_CD8": 1.5, "Teffector/EM_CD4": 0.65, "Trm_gut_CD8": 0.2, "Tem/emra_CD8": -0.6, "NK_CD56bright_CD16-": 0.5}
    },
    {
      "name": "u15_tissue_residency",
      "bias": -0.8,
      "genes": {"CD69": 1.3, "RGS1": 0.6, "CXCR4": 0.2, "ZFP36L2": 0.2, "ITGA4": 0.2, "ITGB1": 0.4, "BHLHE40": 0.5, "HOPX": 0.5, "ANXA1": 0.3, "CCR7": -0.8, "SELL": -0.6, "KLF2": -0.5, "S1PR5": -0.5},
      "out": {"Trm_Th1/Th17": 0.9, "Trm_gut_CD8": 0.9, "Trm/em_CD8": 0.55, "Teffector/EM_CD4": -0.15, "Tnaive/CM_CD4": -0.5, "Tnaive/CM_CD8": -0.5, "Tnaive/CM_CD4_activated": -0.25, "Tem/emra_CD8": -0.3, "Tfh": 0.15}
    },
    {
      "name": "u16_Th17_resident_helper",
      "bias": -0.8,
      "genes": {"KLRB1": 1.5, "RORA": 1.0, "CCL20": 1.5, "AQP3": 0.6, "IL7R": 0.6, "IL32": 0.3, "LTB": 0.2, "CD69": 0.5, "IFNG": 0.4, "GZMB": -0.6, "FGFBP2": -0.7, "CD8B": -0.8},
      "out": {"Trm_Th1/Th17": 1.5, "Teffector/EM_CD4": 0.2, "Tfh": -0.25, "Trm_gut_CD8": 0.25}
    },
    {
      "name": "u17_gut_resident_cytotoxic",
      "bias": -1.2,
      "genes": {"S100B": 1.3, "CD160": 0.8, "KLRB1": 0.9, "HOPX": 0.7, "KLRC1": 0.6, "CD69": 0.9, "CCL5": 0.5, "GZMA": 0.5, "GZMB": 0.4, "PRF1": 0.3, "ITGA4": 0.25, "IL7R": -0.6, "GZMK": -0.9, "FGFBP2": -0.8, "SELL": -0.8, "LEF1": -0.8},
      "out": {"Trm_gut_CD8": 1.6, "Trm/em_CD8": -0.2, "Tem/emra_CD8": -0.2}
    },
    {
      "name": "u18_gut_CD8_combination",
      "bias": -1.7,
      "genes": {"CD8A": 0.8, "CD8B": 1.2, "CD69": 0.7, "KLRB1": 0.8, "S100B": 0.9, "GZMB": 0.5, "LGALS3": 0.4, "GZMK": -0.7, "FGFBP2": -0.8, "CCR7": -0.8},
      "out": {"Trm_gut_CD8": 1.4}
    },
    {
      "name": "u19_CD4_effector_memory",
      "bias": -0.7,
      "genes": {"IL7R": 0.7, "S100A4": 0.8, "ANXA1": 0.6, "GZMK": 0.6, "GZMA": 0.5, "IL32": 0.4, "LGALS1": 0.3, "CCL5": 0.4, "CD8A": -0.8, "CD8B": -1.2, "KLRB1": -0.6, "CCR7": -0.6, "LEF1": -0.7, "CTLA4": -0.9, "MAF": -0.4},
      "out": {"Teffector/EM_CD4": 1.3}
    },
    {
      "name": "u20_regulatory_T_identity",
      "bias": -0.8,
      "genes": {"CTLA4": 2.0, "TIGIT": 1.1, "TNFRSF18": 1.4, "TNFRSF4": 1.1, "IL32": 0.2, "BATF": 0.5, "DUSP4": 0.8, "PRDM1": 0.3, "IL7R": -0.7, "GZMB": -0.7, "FGFBP2": -0.7},
      "out": {"Tregs": 2.1, "Tfh": 0.2, "Tnaive/CM_CD4_activated": -0.3}
    },
    {
      "name": "u21_regulatory_T_support",
      "bias": -1.1,
      "genes": {"TIGIT": 1.1, "IL32": 0.4, "LGALS1": 0.4, "DUSP4": 0.7, "PIM2": 0.5, "BATF": 0.4, "TNFRSF1B": 0.6, "IL7R": -0.6, "TCF7": -0.6, "GNLY": -1.0, "NKG7": -0.5},
      "out": {"Tregs": 1.1}
    },
    {
      "name": "u22_follicular_helper_identity",
      "bias": -0.7,
      "genes": {"CXCR5": 2.5, "MAF": 1.2, "POU2AF1": 0.7, "CD27": 0.6, "TIGIT": 0.4, "ITM2A": 0.5, "IL6ST": 0.4, "CXCR4": 0.2, "CD69": 0.2, "IL7R": -0.4, "GZMB": -0.7, "CD8B": -1.0, "MS4A1": -1.5, "CD79A": -1.5},
      "out": {"Tfh": 2.0}
    },
    {
      "name": "u23_follicular_helper_combination",
      "bias": -1.2,
      "genes": {"MAF": 1.2, "CXCR5": 1.5, "POU2AF1": 0.8, "TIGIT": 0.5, "CD27": 0.4, "CD69": 0.3, "TNFRSF18": -0.8, "CTLA4": -0.4, "MS4A1": -1.0, "CD79A": -1.0},
      "out": {"Tfh": 1.2}
    },
    {
      "name": "u24_immediate_early_activation",
      "bias": -1.2,
      "genes": {"FOS": 0.7, "JUN": 0.6, "JUNB": 0.6, "FOSB": 0.7, "EGR1": 0.8, "NR4A1": 0.7, "NR4A2": 0.5, "NR4A3": 0.7, "DUSP1": 0.4, "IER2": 0.4, "CD69": 0.4, "NFKBIA": 0.3},
      "out": {"Tnaive/CM_CD4_activated": 0.7, "Tnaive/CM_CD4": -0.4, "Tnaive/CM_CD8": -0.15, "Trm_Th1/Th17": 0.15, "Tregs": 0.1}
    },
    {
      "name": "u25_activated_naive_combination",
      "bias": -2.6,
      "genes": {"CCR7": 1.0, "TCF7": 0.8, "LEF1": 0.8, "LTB": 0.4, "FOS": 0.6, "JUN": 0.5, "FOSB": 0.6, "NR4A1": 0.7, "CD69": 0.4, "HSPA1A": 0.4, "HSPA1B": 0.3, "DUSP1": 0.3, "CCL5": -1.0, "CD8B": -1.0, "GZMB": -1.0},
      "out": {"Tnaive/CM_CD4_activated": 1.6, "Tnaive/CM_CD4": -0.3}
    },
    {
      "name": "u26_activated_T_stress_support",
      "bias": -2.0,
      "genes": {"HSPA1A": 0.8, "HSPA1B": 0.8, "DNAJB1": 0.6, "HSPA6": 0.8, "HSPH1": 0.4, "CD69": 0.3, "CCR7": 0.4, "TCF7": 0.4, "TRAC": 0.3, "CD3D": 0.3},
      "out": {"Tnaive/CM_CD4_activated": 0.8}
    },
    {
      "name": "u27_resting_naive_quiescence",
      "bias": -1.0,
      "genes": {"TXNIP": 0.6, "KLF2": 0.7, "TSC22D3": 0.3, "BTG1": 0.25, "BACH2": 0.6, "LEF1": 0.7, "TCF7": 0.6, "SELL": 0.4, "PIK3IP1": 0.5, "FOS": -0.6, "JUN": -0.4, "NR4A1": -0.8, "CD69": -0.5, "GZMK": -0.6, "CCL5": -0.5},
      "out": {"Tnaive/CM_CD4": 0.7, "Tnaive/CM_CD8": 0.7, "Tnaive/CM_CD4_activated": -0.3}
    },
    {
      "name": "u28_nonterminal_CD8_memory",
      "bias": -1.0,
      "genes": {"CCL5": 0.9, "CTSW": 0.4, "CD8A": 0.6, "CD8B": 0.8, "IL7R": 0.5, "LTB": 0.3, "GZMA": 0.4, "CD27": 0.2, "GZMK": 0.6, "NKG7": 0.2, "FGFBP2": -1.0, "GNLY": -0.7, "GZMB": -0.3, "CCR7": -0.7, "LEF1": -0.7},
      "out": {"Trm/em_CD8": 1.0, "Trm_gut_CD8": 0.2}
    },
    {
      "name": "u29_CD16_NK",
      "bias": -0.8,
      "genes": {"FCGR3A": 1.6, "FGFBP2": 0.9, "CX3CR1": 0.7, "SPON2": 0.6, "KLRF1": 0.6, "ADGRG1": 0.5, "S1PR5": 0.6, "PRF1": 0.4, "GZMB": 0.4, "XCL1": -0.5, "XCL2": -0.5, "KLRC1": -0.2, "CD3D": -1.1, "TRAC": -1.1, "LYZ": -0.8},
      "out": {"NK_CD16+": 1.6, "NK_CD56bright_CD16-": -0.7, "Tem/emra_CD8": 0.2}
    },
    {
      "name": "u30_CD56bright_NK",
      "bias": -0.8,
      "genes": {"XCL1": 1.6, "XCL2": 1.6, "KLRC1": 0.8, "GZMK": 0.8, "KLRD1": 0.4, "IL2RB": 0.5, "GZMM": 0.4, "CD7": 0.3, "KLRC2": 0.3, "FCGR3A": -1.1, "FGFBP2": -1.0, "GNLY": -0.3, "CD3D": -1.0, "TRAC": -1.0},
      "out": {"NK_CD56bright_CD16-": 1.7, "NK_CD16+": -0.4}
    },
    {
      "name": "u31_nonterminal_NK_support",
      "bias": -1.2,
      "genes": {"TCF7": 0.8, "XCL1": 0.8, "XCL2": 0.8, "GZMK": 0.7, "SELL": 0.5, "IL7R": 0.4, "KLRD1": 0.6, "NKG7": 0.5, "KLRC1": 0.6, "CD3D": -1.2, "TRAC": -1.2, "CD3E": -1.0, "FCGR3A": -0.8, "FGFBP2": -0.8},
      "out": {"NK_CD56bright_CD16-": 1.2}
    },
    {
      "name": "u32_innate_lymphocyte_reinforcement",
      "bias": -0.8,
      "genes": {"KLRD1": 0.8, "GNLY": 1.0, "NKG7": 0.7, "TYROBP": 0.6, "FCER1G": 0.5, "SH2D1B": 0.8, "NCR3": 0.7, "KIR3DL1": 0.6, "TRAC": -1.4, "CD3D": -1.4, "CD3E": -1.0, "CD8B": -0.7, "LYZ": -1.0},
      "out": {"NK_CD16+": 0.8, "NK_CD56bright_CD16-": 0.8}
    },
    {
      "name": "u33_naive_B_identity",
      "bias": -0.7,
      "genes": {"TCL1A": 2.2, "IGHD": 1.6, "FCER2": 1.2, "IL4R": 0.7, "VPREB3": 0.8, "IGHM": 0.6, "YBX3": 0.3, "FCMR": 0.6, "CR2": 0.5, "BACH2": 0.5, "FCRL5": -0.8, "ITGAX": -0.6, "CD27": -0.5, "IGHG1": -0.5, "IGHA1": -0.5},
      "out": {"Naive B cells": 1.5, "Memory B cells": -0.25, "ABCs": -0.4}
    },
    {
      "name": "u34_naive_B_combination",
      "bias": -1.2,
      "genes": {"TCL1A": 1.5, "IGHD": 1.3, "FCER2": 1.0, "VPREB3": 0.6, "IGHM": 0.6},
      "out": {"Naive B cells": 1.0, "Memory B cells": -0.3, "ABCs": -0.3}
    },
    {
      "name": "u35_memory_B_identity",
      "bias": -0.6,
      "genes": {"CD27": 1.4, "CD82": 0.5, "GPR183": 0.6, "CD44": 0.4, "BANK1": 0.4, "IGHG1": 0.7, "IGHG2": 0.7, "IGHG3": 0.7, "IGHA1": 0.7, "IGHA2": 0.7, "IGHM": 0.15, "CD22": 0.4, "TCL1A": -1.4, "IGHD": -0.9, "FCER2": -0.7, "MZB1": -1.0, "JCHAIN": -0.5},
      "out": {"Memory B cells": 1.3}
    },
    {
      "name": "u36_class_switched_B",
      "bias": -0.3,
      "genes": {"IGHG1": 1.0, "IGHG2": 0.8, "IGHG3": 0.8, "IGHG4": 0.8, "IGHA1": 1.0, "IGHA2": 0.8, "IGHGP": 0.4, "IGHM": -0.4, "IGHD": -0.6, "MZB1": -0.9, "JCHAIN": -0.6, "DERL3": -0.6},
      "out": {"Memory B cells": 1.1, "ABCs": 0.6}
    },
    {
      "name": "u37_unswitched_memory_B",
      "bias": -1.1,
      "genes": {"IGHM": 0.7, "CD27": 1.2, "GPR183": 0.5, "CD82": 0.4, "MS4A1": 0.6, "BANK1": 0.4, "TCL1A": -1.1, "IGHD": -0.5, "FCER2": -0.7, "MZB1": -1.0},
      "out": {"Memory B cells": 1.1}
    },
    {
      "name": "u38_atypical_B_identity",
      "bias": -0.8,
      "genes": {"FCRL5": 2.4, "ITGAX": 2.2, "ZEB2": 0.8, "LILRB1": 0.7, "HCK": 0.6, "LST1": 0.3, "FGR": 0.5, "SOX4": 0.3, "TNFRSF1B": 0.3, "TCL1A": -1.0, "IGHD": -0.6, "FCER2": -0.7},
      "out": {"ABCs": 1.9, "Memory B cells": -0.2, "Naive B cells": -0.3}
    },
    {
      "name": "u39_atypical_B_combination",
      "bias": -1.5,
      "genes": {"FCRL5": 1.4, "ITGAX": 1.2, "CD79A": 0.6, "MS4A1": 0.6, "CD79B": 0.4, "ZEB2": 0.5, "FGR": 0.5, "HCK": 0.4, "TCL1A": -0.8, "IGHD": -0.5, "LYZ": -0.8, "C1QA": -0.7, "NKG7": -0.7},
      "out": {"ABCs": 1.5}
    },
    {
      "name": "u40_secretory_apparatus",
      "bias": -1.8,
      "genes": {"SSR4": 0.8, "SEC11C": 0.6, "SPCS2": 0.4, "FKBP11": 0.8, "DERL3": 1.0, "TXNDC5": 0.8, "XBP1": 0.7, "MZB1": 0.8, "HSP90B1": 0.4, "PPIB": 0.3, "PDIA4": 0.5, "PDIA6": 0.4},
      "out": {"Plasma cells": 1.2, "Plasmablasts": 1.2, "Memory B cells": -0.25, "Naive B cells": -0.25, "ABCs": -0.25}
    },
    {
      "name": "u41_mature_plasma",
      "bias": -0.6,
      "genes": {"JCHAIN": 1.2, "SDC1": 1.0, "TNFRSF17": 0.8, "MZB1": 0.5, "DERL3": 0.6, "XBP1": 0.4, "ELL2": 0.5, "CD38": 0.5, "IGHA1": 0.4, "IGHA2": 0.4, "SLAMF7": 0.5, "CD79A": -0.3, "MS4A1": -0.8, "MKI67": -1.3, "STMN1": -0.8, "HMGB2": -0.6, "TUBA1B": -0.35, "HLA-DRA": -0.4},
      "out": {"Plasma cells": 1.2, "Plasmablasts": -0.2}
    },
    {
      "name": "u42_plasmablast_proliferation",
      "bias": -1.0,
      "genes": {"MKI67": 2.0, "STMN1": 1.1, "TUBA1B": 0.7, "HMGB2": 0.9, "H2AZ1": 0.5, "HMGN2": 0.6, "UBE2S": 0.7, "CKS2": 0.8, "NASP": 0.5, "TUBB": 0.4, "DUT": 0.5, "MZB1": 0.3, "JCHAIN": 0.3},
      "out": {"Plasmablasts": 1.3, "Plasma cells": -0.7}
    },
    {
      "name": "u43_plasmablast_precursor_state",
      "bias": -1.1,
      "genes": {"CD38": 0.8, "CD79A": 0.6, "HLA-DRA": 0.5, "CD74": 0.4, "IRF4": 0.8, "PRDM1": 0.8, "XBP1": 0.5, "MZB1": 0.5, "JCHAIN": 0.3, "CD27": 0.4, "SDC1": -0.7, "SLAMF7": -0.4, "MS4A1": -0.8, "TCL1A": -1.0},
      "out": {"Plasmablasts": 1.1, "Plasma cells": -0.1}
    },
    {
      "name": "u44_cycling_secretory_combination",
      "bias": -2.0,
      "genes": {"MKI67": 1.0, "STMN1": 0.6, "HMGB2": 0.5, "TUBA1B": 0.4, "CKS2": 0.5, "MZB1": 0.8, "JCHAIN": 0.7, "DERL3": 0.6, "XBP1": 0.5, "MS4A1": -0.7, "CD3D": -1.0, "NKG7": -0.7},
      "out": {"Plasmablasts": 1.2}
    },
    {
      "name": "u45_classical_monocyte_inflammation",
      "bias": -0.7,
      "genes": {"S100A8": 1.2, "S100A9": 1.2, "S100A12": 1.2, "FCN1": 1.2, "VCAN": 1.0, "CD14": 0.6, "LYZ": 0.3, "IL1B": 0.5, "RETN": 0.8, "MNDA": 0.3, "C1QA": -0.7, "C1QB": -0.7, "FCGR3A": -0.5},
      "out": {"Classical monocytes": 1.5, "Intermediate macrophages": 0.2, "Nonclassical monocytes": -0.6}
    },
    {
      "name": "u46_classical_monocyte_receptors",
      "bias": -1.0,
      "genes": {"CD14": 1.0, "FCN1": 1.0, "VCAN": 0.8, "FPR1": 0.7, "CSF3R": 0.8, "TREM1": 0.9, "MCEMP1": 0.8, "LILRA5": 0.6, "C5AR1": 0.5, "PLBD1": 0.4, "S100A12": 0.5, "FCGR3A": -0.5, "C1QC": -0.7, "FABP4": -0.8},
      "out": {"Classical monocytes": 1.0, "DC2": -0.3, "Intermediate macrophages": 0.2}
    },
    {
      "name": "u47_nonclassical_monocyte_identity",
      "bias": -0.8,
      "genes": {"FCGR3A": 1.6, "MS4A7": 1.1, "LST1": 0.7, "LILRB1": 0.6, "LILRB2": 0.5, "IFITM3": 0.5, "SAT1": 0.2, "CX3CR1": 0.9, "RHOC": 0.4, "CFD": 0.4, "S100A8": -0.9, "S100A9": -0.8, "FCN1": -0.7, "C1QA": -0.6, "C1QB": -0.6, "NKG7": -0.8, "GNLY": -1.0},
      "out": {"Nonclassical monocytes": 1.6, "Classical monocytes": -0.4, "Intermediate macrophages": 0.3}
    },
    {
      "name": "u48_nonclassical_myeloid_combination",
      "bias": -1.4,
      "genes": {"FCGR3A": 1.2, "LST1": 0.6, "MS4A7": 1.0, "CSF1R": 0.7, "SPI1": 0.4, "IFITM2": 0.3, "LYZ": 0.4, "GNLY": -1.1, "PRF1": -0.6, "CCL5": -0.7, "S100A12": -0.7, "C1QC": -0.8, "MRC1": -0.6},
      "out": {"Nonclassical monocytes": 1.2}
    },
    {
      "name": "u49_macrophage_differentiation",
      "bias": -1.0,
      "genes": {"MRC1": 1.0, "CD163": 1.0, "MSR1": 0.8, "VSIG4": 0.9, "C1QA": 0.6, "C1QB": 0.6, "C1QC": 0.6, "APOE": 0.6, "APOC1": 0.5, "CD5L": 1.0, "LGMN": 0.4, "STAB1": 0.7, "S100A8": -0.5, "FCN1": -0.5},
      "out": {"Erythrophagocytic macrophages": 0.9, "Intermediate macrophages": 0.9, "Alveolar macrophages": 0.9, "Classical monocytes": -0.35, "Nonclassical monocytes": -0.35}
    },
    {
      "name": "u50_erythrophagocytic_iron_handling",
      "bias": -0.8,
      "genes": {"HMOX1": 1.6, "SLC40A1": 1.7, "CD163": 1.1, "FTL": 0.2, "FTH1": 0.2, "BLVRB": 0.6, "SLC25A37": 0.5, "HBB": 0.3, "NUPR1": 0.6, "CD5L": 0.8, "MRC1": 0.4, "MARCO": -0.5, "FABP4": -0.8},
      "out": {"Erythrophagocytic macrophages": 1.7, "Intermediate macrophages": -0.3, "Alveolar macrophages": -0.6}
    },
    {
      "name": "u51_erythrophagocytic_scavenging",
      "bias": -1.3,
      "genes": {"VSIG4": 1.2, "CD5L": 1.3, "CD163": 1.0, "MRC1": 0.5, "APOC1": 0.5, "C1QC": 0.5, "HMOX1": 0.9, "SLC40A1": 0.9, "STAB1": 0.5, "RNASE1": 0.5, "FABP4": -0.8, "INHBA": -0.5},
      "out": {"Erythrophagocytic macrophages": 1.2, "Intermediate macrophages": 0.1, "Alveolar macrophages": -0.25}
    },
    {
      "name": "u52_alveolar_lipid_program",
      "bias": -0.7,
      "genes": {"FABP4": 2.2, "MARCO": 1.6, "INHBA": 1.3, "FABP5": 0.5, "LPL": 0.8, "CYP27A1": 0.7, "CES1": 0.7, "LGALS3": 0.4, "APOC1": 0.4, "APOE": 0.3, "SLC40A1": -0.3},
      "out": {"Alveolar macrophages": 1.7, "Intermediate macrophages": -0.4, "Erythrophagocytic macrophages": -0.5}
    },
    {
      "name": "u53_alveolar_support",
      "bias": -1.3,
      "genes": {"FABP4": 1.8, "MARCO": 1.4, "NUPR1": 0.6, "MCEMP1": 0.6, "GPNMB": 0.7, "CEBPB": 0.4, "LPL": 0.6, "ABCA1": 0.6, "LIPA": 0.4, "LGALS3": 0.3, "CD36": 0.7},
      "out": {"Alveolar macrophages": 1.2, "Erythrophagocytic macrophages": -0.2}
    },
    {
      "name": "u54_intermediate_macrophage_transition",
      "bias": -1.6,
      "genes": {"FCN1": 0.8, "VCAN": 0.7, "LYZ": 0.4, "CD68": 0.6, "CTSS": 0.5, "LST1": 0.5, "MS4A7": 0.6, "C1QA": 0.7, "C1QB": 0.7, "C1QC": 0.7, "APOE": 0.5, "AIF1": 0.3, "FABP4": -1.3, "MARCO": -0.8, "SLC40A1": -1.0, "HMOX1": -0.8, "S100A12": -0.6},
      "out": {"Intermediate macrophages": 1.3, "Classical monocytes": -0.15, "Nonclassical monocytes": -0.1}
    },
    {
      "name": "u55_intermediate_macrophage_activation",
      "bias": -1.4,
      "genes": {"IL1B": 0.9, "CXCL8": 0.8, "CXCL2": 0.8, "CXCL3": 0.8, "CCL3": 0.5, "CCL4": 0.4, "CCL2": 0.7, "TNF": 0.6, "NFKBIA": 0.2, "C15orf48": 0.9, "SPP1": 0.6, "GPNMB": 0.5, "C1QA": 0.3, "LYZ": 0.4, "NKG7": -0.8, "CD3D": -0.8, "FABP4": -0.8, "SLC40A1": -0.8},
      "out": {"Intermediate macrophages": 0.9, "Classical monocytes": 0.35, "Alveolar macrophages": 0.1}
    },
    {
      "name": "u56_intermediate_macrophage_presentation",
      "bias": -1.4,
      "genes": {"HLA-DRA": 0.5, "HLA-DRB1": 0.5, "HLA-DPA1": 0.4, "HLA-DPB1": 0.4, "CD74": 0.5, "CTSS": 0.5, "C1QA": 0.6, "C1QB": 0.6, "CD68": 0.5, "MS4A7": 0.4, "APOE": 0.5, "FABP4": -1.2, "MARCO": -0.8, "SLC40A1": -0.8, "CD79A": -1.2, "MS4A1": -1.2, "CD1C": -0.8, "CLEC10A": -0.8},
      "out": {"Intermediate macrophages": 0.9, "Erythrophagocytic macrophages": -0.15, "Alveolar macrophages": -0.15}
    },
    {
      "name": "u57_DC2_identity",
      "bias": -0.6,
      "genes": {"CD1C": 2.5, "CLEC10A": 2.3, "IRF4": 0.8, "HLA-DQA1": 0.4, "HLA-DQB1": 0.4, "CST3": 0.4, "CD74": 0.3, "CD163": -0.7, "C1QA": -0.8, "C1QB": -0.8, "S100A8": -0.6, "NKG7": -0.8, "MS4A1": -1.0, "CD79A": -1.0},
      "out": {"DC2": 2.3, "Erythrophagocytic macrophages": -0.3, "Intermediate macrophages": -0.3, "Alveolar macrophages": -0.3, "Classical monocytes": -0.3, "Nonclassical monocytes": -0.3}
    },
    {
      "name": "u58_DC2_accessory_program",
      "bias": -1.1,
      "genes": {"CLEC10A": 1.3, "CD1C": 1.4, "CD302": 0.6, "CPVL": 0.7, "PLD3": 0.5, "CST3": 0.4, "HLA-DQA2": 0.7, "HLA-DQB1": 0.4, "HLA-DMB": 0.4, "IRF8": 0.4, "RNASE2": 0.6, "LAMP3": 0.6, "FSCN1": 0.6, "CD83": 0.4, "C1QC": -0.8, "FCN1": -0.6, "S100A9": -0.6, "CD79A": -1.0, "MS4A1": -1.0},
      "out": {"DC2": 1.3}
    },
    {
      "name": "u59_DC2_MHC_dominance",
      "bias": -1.3,
      "genes": {"HLA-DRA": 0.6, "HLA-DRB1": 0.5, "HLA-DPA1": 0.4, "HLA-DPB1": 0.4, "CD74": 0.6, "HLA-DQA1": 0.4, "HLA-DQB1": 0.4, "HLA-DQA2": 0.5, "CST3": 0.5, "LYZ": 0.3, "FCN1": -0.6, "S100A8": -0.8, "S100A9": -0.8, "C1QA": -0.8, "C1QB": -0.8, "CD163": -0.6, "FCGR3A": -0.6, "MS4A1": -1.2, "CD79A": -1.2, "IGKC": -0.5, "MZB1": -1.0},
      "out": {"DC2": 1.0}
    },
    {
      "name": "u60_nonclassical_vascular_support",
      "bias": -1.7,
      "genes": {"CDKN1A": 0.7, "IFITM3": 0.6, "IFITM2": 0.3, "PECAM1": 0.8, "CX3CR1": 0.9, "FCGR3A": 1.0, "LST1": 0.7, "MS4A7": 0.6, "CFD": 0.5, "AIF1": 0.3, "NKG7": -1.0, "GNLY": -1.0, "S100A8": -0.8, "S100A9": -0.8, "C1QA": -0.7, "C1QB": -0.7},
      "out": {"Nonclassical monocytes": 0.9}
    },
    {
      "name": "u61_naive_T_core_combination",
      "bias": -1.0,
      "genes": {"CCR7": 1.2, "TCF7": 1.0, "LEF1": 1.0, "SELL": 0.6, "LTB": 0.3},
      "out": {"Tnaive/CM_CD4": 1.3, "Tnaive/CM_CD8": 1.3, "Tnaive/CM_CD4_activated": 1.2, "Trm_Th1/Th17": -0.3, "Trm_gut_CD8": -0.3, "Trm/em_CD8": -0.3, "Tem/emra_CD8": -0.3, "Teffector/EM_CD4": -0.3}
    },
    {
      "name": "u62_Th1_resident_helper_support",
      "bias": -1.3,
      "genes": {"IFNG": 1.1, "CCL20": 1.2, "KLRB1": 0.7, "IL7R": 0.6, "CD69": 0.6, "RORA": 0.5, "BHLHE40": 0.5, "TNF": 0.4, "CCL3": 0.3, "IL32": 0.2, "GZMB": -0.6, "GNLY": -0.7, "CD8B": -0.9, "FCGR3A": -0.7},
      "out": {"Trm_Th1/Th17": 1.0, "Teffector/EM_CD4": 0.2, "Trm_gut_CD8": 0.1}
    },
    {
      "name": "u63_CD8_effector_identity_support",
      "bias": -1.4,
      "genes": {"RUNX3": 1.0, "CCL5": 0.8, "CTSW": 0.7, "CD8A": 0.8, "LINC02446": 1.0, "HOPX": 0.5, "CMC1": 0.4, "CCL4": 0.4, "IL7R": -0.25, "CCR7": -0.5, "CD3D": 0.3, "TRAC": 0.3, "GNLY": -0.3},
      "out": {"Trm/em_CD8": 0.5, "Trm_gut_CD8": 0.4, "Tem/emra_CD8": 0.5, "Teffector/EM_CD4": -0.25, "Tfh": -0.2, "Tregs": -0.2}
    },
    {
      "name": "u64_plasmablast_biosynthetic_combination",
      "bias": -2.9,
      "genes": {"MZB1": 1.2, "JCHAIN": 1.0, "XBP1": 0.6, "MKI67": 0.8, "STMN1": 0.7, "HMGB2": 0.6, "HMGN2": 0.5, "TUBA1B": 0.5, "MTHFD2": 0.8, "NPM1": 0.25, "NCL": 0.25, "MYC": 0.7, "SDC1": -0.7, "MS4A1": -1.0, "CD3D": -1.5, "TRAC": -1.0, "NKG7": -1.0, "LYZ": -1.0},
      "out": {"Plasmablasts": 1.1, "Plasma cells": -0.2}
    }
  ],
  "type_bias": {
    "Trm_Th1/Th17": -1.0,
    "Trm_gut_CD8": -1.5,
    "Erythrophagocytic macrophages": -1.0,
    "Trm/em_CD8": -0.3,
    "Memory B cells": 0.4,
    "Tregs": -0.4,
    "Naive B cells": -0.5,
    "Plasma cells": -0.2,
    "Teffector/EM_CD4": 0.5,
    "Tem/emra_CD8": -0.7,
    "DC2": -0.3,
    "Tfh": 0.1,
    "Tnaive/CM_CD4": 0.0,
    "Intermediate macrophages": 0.3,
    "Alveolar macrophages": -1.0,
    "NK_CD16+": -0.5,
    "Classical monocytes": -0.3,
    "Nonclassical monocytes": -0.5,
    "Tnaive/CM_CD8": -0.2,
    "ABCs": -1.4,
    "NK_CD56bright_CD16-": -0.5,
    "Tnaive/CM_CD4_activated": -1.6,
    "Plasmablasts": -1.0
  }
}
```