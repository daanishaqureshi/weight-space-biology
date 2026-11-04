I relied on canonical lineage markers, combinations of subtype markers, and negative weights for competing identities. Paired ReLU units gate proliferation and activation by cellular context. These are untrained heuristic weights; closely related T-cell states are especially uncertain.

```json
{
  "units": [
    {
      "name": "T_lineage",
      "bias": -1.0,
      "genes": {"CD3D": 1.4, "CD3E": 1.4, "TRAC": 1.3, "TRBC1": 1.0, "TRBC2": 1.0, "CD3G": 0.8, "LCK": 0.8, "CD2": 0.6, "CD7": 0.6, "BCL11B": 0.7, "LTB": 0.5, "IL32": 0.4},
      "out": {"Trm_Th1/Th17": 1.2, "Trm_gut_CD8": 1.2, "Trm/em_CD8": 1.2, "Tregs": 1.2, "Teffector/EM_CD4": 1.2, "Tem/emra_CD8": 1.2, "Tfh": 1.2, "Tnaive/CM_CD4": 1.2, "Tnaive/CM_CD8": 1.2, "Tnaive/CM_CD4_activated": 1.2, "NK_CD16+": -0.8, "NK_CD56bright_CD16-": -0.8, "Memory B cells": -0.4, "Naive B cells": -0.4, "ABCs": -0.4, "DC2": -0.6, "Classical monocytes": -0.6, "Nonclassical monocytes": -0.6, "Intermediate macrophages": -0.6, "Alveolar macrophages": -0.6, "Erythrophagocytic macrophages": -0.6, "Plasma cells": -0.3, "Plasmablasts": -0.3}
    },
    {
      "name": "B_lineage",
      "bias": -1.3,
      "genes": {"CD79A": 1.8, "MS4A1": 1.8, "CD79B": 1.5, "CD19": 1.3, "CD22": 1.0, "BANK1": 0.8, "CD37": 0.7, "CD74": 0.6, "CD72": 0.8, "POU2AF1": 0.8, "BLNK": 0.6},
      "out": {"Memory B cells": 1.3, "Naive B cells": 1.3, "ABCs": 1.3, "Trm_Th1/Th17": -0.5, "Trm_gut_CD8": -0.5, "Trm/em_CD8": -0.5, "Tregs": -0.5, "Teffector/EM_CD4": -0.5, "Tem/emra_CD8": -0.5, "Tfh": -0.5, "Tnaive/CM_CD4": -0.5, "Tnaive/CM_CD8": -0.5, "Tnaive/CM_CD4_activated": -0.5, "NK_CD16+": -0.6, "NK_CD56bright_CD16-": -0.6, "DC2": -0.4, "Classical monocytes": -0.4, "Nonclassical monocytes": -0.4, "Intermediate macrophages": -0.4, "Alveolar macrophages": -0.4, "Erythrophagocytic macrophages": -0.4}
    },
    {
      "name": "Myeloid_lineage",
      "bias": -1.5,
      "genes": {"LYZ": 1.2, "CST3": 1.3, "AIF1": 1.0, "FCER1G": 1.0, "TYROBP": 0.8, "CTSS": 1.1, "LST1": 1.0, "LILRB1": 0.6, "SPI1": 0.6, "CD68": 0.6, "CYBA": 0.6},
      "out": {"DC2": 1.0, "Classical monocytes": 1.0, "Nonclassical monocytes": 1.0, "Intermediate macrophages": 1.0, "Alveolar macrophages": 1.0, "Erythrophagocytic macrophages": 1.0, "Trm_Th1/Th17": -0.65, "Trm_gut_CD8": -0.65, "Trm/em_CD8": -0.65, "Tregs": -0.65, "Teffector/EM_CD4": -0.65, "Tem/emra_CD8": -0.65, "Tfh": -0.65, "Tnaive/CM_CD4": -0.65, "Tnaive/CM_CD8": -0.65, "Tnaive/CM_CD4_activated": -0.65, "Memory B cells": -0.35, "Naive B cells": -0.35, "ABCs": -0.35, "NK_CD16+": -0.1, "NK_CD56bright_CD16-": -0.1, "Plasma cells": -0.3, "Plasmablasts": -0.3}
    },
    {
      "name": "NK_lineage",
      "bias": -1.5,
      "genes": {"GNLY": 1.2, "NKG7": 1.2, "KLRD1": 1.0, "TYROBP": 1.3, "FCER1G": 1.1, "KLRF1": 0.8, "IL2RB": 0.7, "KLRC1": 0.6, "SH2D1B": 0.8, "S1PR5": 0.6, "GZMM": 0.7, "CD3D": -1.4, "CD3E": -1.4, "TRAC": -1.3, "TRBC1": -0.8, "TRBC2": -0.8, "CD3G": -0.8, "CD8B": -0.8, "LYZ": -0.8, "CTSS": -0.8, "C1QA": -0.6},
      "out": {"NK_CD16+": 1.6, "NK_CD56bright_CD16-": 1.6, "Trm_Th1/Th17": -0.65, "Trm_gut_CD8": -0.65, "Trm/em_CD8": -0.65, "Tregs": -0.65, "Teffector/EM_CD4": -0.65, "Tem/emra_CD8": -0.65, "Tfh": -0.65, "Tnaive/CM_CD4": -0.5, "Tnaive/CM_CD8": -0.5, "Tnaive/CM_CD4_activated": -0.5, "Memory B cells": -0.5, "Naive B cells": -0.5, "ABCs": -0.5, "DC2": -0.3, "Classical monocytes": -0.3, "Nonclassical monocytes": -0.3, "Intermediate macrophages": -0.3, "Alveolar macrophages": -0.3, "Erythrophagocytic macrophages": -0.3, "Plasma cells": -0.3, "Plasmablasts": -0.3}
    },
    {
      "name": "Antibody_secreting_lineage",
      "bias": -1.7,
      "genes": {"MZB1": 1.5, "JCHAIN": 1.4, "DERL3": 1.4, "XBP1": 1.3, "FKBP11": 1.1, "TNFRSF17": 1.0, "SDC1": 0.9, "PRDM1": 0.7, "ELL2": 0.7, "SEC11C": 0.6, "TXNDC5": 0.5, "SSR4": 0.5},
      "out": {"Plasma cells": 1.65, "Plasmablasts": 1.65, "Memory B cells": -0.55, "Naive B cells": -0.55, "ABCs": -0.55, "Trm_Th1/Th17": -0.35, "Trm_gut_CD8": -0.35, "Trm/em_CD8": -0.35, "Tregs": -0.35, "Teffector/EM_CD4": -0.35, "Tem/emra_CD8": -0.35, "Tfh": -0.35, "Tnaive/CM_CD4": -0.35, "Tnaive/CM_CD8": -0.35, "Tnaive/CM_CD4_activated": -0.35, "DC2": -0.3, "Classical monocytes": -0.3, "Nonclassical monocytes": -0.3, "Intermediate macrophages": -0.3, "Alveolar macrophages": -0.3, "Erythrophagocytic macrophages": -0.3, "NK_CD16+": -0.3, "NK_CD56bright_CD16-": -0.3}
    },
    {
      "name": "Naive_B_program",
      "bias": -0.6,
      "genes": {"TCL1A": 3.0, "IGHD": 2.4, "FCER2": 1.8, "IL4R": 0.7, "VPREB3": 0.7, "CR2": 1.0, "FCMR": 0.5, "IGHM": 1.0},
      "out": {"Naive B cells": 1.0, "Memory B cells": -0.4, "ABCs": -0.4}
    },
    {
      "name": "Switched_memory_B",
      "bias": -1.1,
      "genes": {"IGHA1": 1.4, "IGHA2": 1.4, "IGHG1": 1.4, "IGHG2": 1.4, "IGHG3": 1.4, "IGHG4": 1.4, "CD79A": 0.5, "MS4A1": 0.5, "CD27": 0.8, "TCL1A": -1.3, "IGHD": -0.5, "MZB1": -1.0, "DERL3": -1.0, "JCHAIN": -0.5},
      "out": {"Memory B cells": 1.1, "Naive B cells": -0.4, "ABCs": 0.2}
    },
    {
      "name": "Memory_B_surface_program",
      "bias": -1.2,
      "genes": {"CD27": 2.1, "GPR183": 0.8, "CD44": 0.6, "CD82": 0.6, "BANK1": 0.5, "MS4A1": 0.4, "CD79A": 0.4, "TCL1A": -1.7, "IGHD": -0.7},
      "out": {"Memory B cells": 1.0, "Naive B cells": -0.3, "ABCs": 0.2}
    },
    {
      "name": "Atypical_B_receptors",
      "bias": -1.8,
      "genes": {"FCRL5": 4.0, "ITGAX": 3.0, "CD72": 1.0, "ZEB2": 1.0, "LILRB1": 0.7, "TCL1A": -2.0, "IGHD": -0.8, "LYZ": -1.5, "C1QA": -1.5, "GNLY": -1.0, "TRAC": -1.0},
      "out": {"ABCs": 1.2, "Memory B cells": -0.2, "Naive B cells": -0.3}
    },
    {
      "name": "Atypical_B_innate_program",
      "bias": -3.2,
      "genes": {"MS4A1": 1.0, "CD79A": 1.0, "CD19": 0.8, "FCRL5": 2.0, "ITGAX": 1.5, "FGR": 1.0, "LGALS3": 0.8, "ALOX5AP": 0.7, "LILRB1": 0.8, "IFITM3": 0.4, "CD44": 0.4, "ZEB2": 0.7, "TCL1A": -1.5, "LYZ": -2.0, "C1QC": -2.0, "TYROBP": -0.8, "NKG7": -1.0, "TRAC": -1.5},
      "out": {"ABCs": 1.1}
    },
    {
      "name": "B_immunoglobulin_context",
      "bias": -1.4,
      "genes": {"IGKC": 0.8, "IGLC1": 0.8, "IGLC2": 0.8, "IGLC3": 0.8, "IGHM": 0.6, "IGHD": 0.6, "MS4A1": 0.6, "CD79A": 0.6, "CD79B": 0.6, "CD37": 0.4, "LYZ": -1.0, "TRAC": -1.0, "GNLY": -1.0},
      "out": {"Naive B cells": 0.8, "Memory B cells": 0.8, "ABCs": 0.8, "Plasma cells": 0.3, "Plasmablasts": 0.3}
    },
    {
      "name": "Terminal_plasma_differentiation",
      "bias": -1.6,
      "genes": {"SDC1": 2.4, "TNFRSF17": 2.0, "ELL2": 1.3, "PRDM1": 0.8, "JCHAIN": 0.5, "DERL3": 0.5, "MZB1": 0.5, "CD38": 1.0, "MKI67": -2.0, "STMN1": -1.2, "HMGB2": -0.6},
      "out": {"Plasma cells": 0.9, "Plasmablasts": -0.2}
    },
    {
      "name": "Plasmablast_cycle_positive",
      "bias": -2.6,
      "genes": {"MKI67": 4.0, "STMN1": 2.2, "HMGB2": 1.2, "CKS2": 1.6, "H2AZ1": 0.6, "H2AZ2": 0.5, "HMGA1": 0.6, "TUBB": 0.4, "TUBA1B": 0.4, "UBE2S": 1.2, "MTHFD2": 0.7, "DUT": 0.6, "NME2": 0.25},
      "out": {"Plasmablasts": 1.6, "Plasma cells": -0.6}
    },
    {
      "name": "Cancel_cycle_outside_secretory_context",
      "bias": -2.6,
      "genes": {"MKI67": 4.0, "STMN1": 2.2, "HMGB2": 1.2, "CKS2": 1.6, "H2AZ1": 0.6, "H2AZ2": 0.5, "HMGA1": 0.6, "TUBB": 0.4, "TUBA1B": 0.4, "UBE2S": 1.2, "MTHFD2": 0.7, "DUT": 0.6, "NME2": 0.25, "MZB1": -3.0, "DERL3": -3.0, "JCHAIN": -2.0, "XBP1": -2.0, "TNFRSF17": -2.0, "SDC1": -2.0, "FKBP11": -1.5},
      "out": {"Plasmablasts": -1.6, "Plasma cells": 0.6}
    },
    {
      "name": "Tissue_macrophage_core",
      "bias": -1.0,
      "genes": {"C1QA": 1.5, "C1QB": 1.5, "C1QC": 1.5, "APOC1": 1.1, "APOE": 0.8, "MRC1": 1.0, "CD163": 0.8, "MSR1": 0.8, "VSIG4": 1.0, "CD5L": 0.8, "LGMN": 0.5},
      "out": {"Intermediate macrophages": 1.1, "Alveolar macrophages": 1.1, "Erythrophagocytic macrophages": 1.1, "Classical monocytes": -0.65, "Nonclassical monocytes": -0.65, "DC2": -0.4}
    },
    {
      "name": "Classical_monocyte_program",
      "bias": -1.0,
      "genes": {"S100A8": 2.2, "S100A9": 1.8, "S100A12": 2.2, "FCN1": 1.8, "VCAN": 1.4, "CD14": 1.0, "RETN": 1.2, "FPR1": 0.6, "SELL": 0.4, "MNDA": 0.5, "CSTA": 0.5},
      "out": {"Classical monocytes": 1.2, "Nonclassical monocytes": -0.6, "Intermediate macrophages": -0.3, "Alveolar macrophages": -0.3, "Erythrophagocytic macrophages": -0.3, "DC2": -0.5}
    },
    {
      "name": "Nonclassical_monocyte_program",
      "bias": -1.5,
      "genes": {"FCGR3A": 3.0, "MS4A7": 1.6, "LST1": 0.7, "IFITM3": 0.7, "LILRB1": 0.8, "CX3CR1": 1.2, "LILRA5": 1.2, "PELATON": 0.5, "RHOC": 0.5, "MTSS1": 0.5, "CFD": 0.5, "S100A8": -1.5, "S100A12": -1.5, "FCN1": -0.7, "C1QA": -0.8, "C1QC": -0.8, "MRC1": -0.5},
      "out": {"Nonclassical monocytes": 1.25, "Classical monocytes": -0.2, "Intermediate macrophages": -0.15, "Alveolar macrophages": -0.15, "Erythrophagocytic macrophages": -0.15}
    },
    {
      "name": "DC2_specific_program",
      "bias": -1.5,
      "genes": {"CD1C": 3.5, "CLEC10A": 3.2, "DNASE1L3": 1.5, "HLA-DQA1": 0.6, "HLA-DQB1": 0.6, "CD74": 0.5, "HLA-DPA1": 0.4, "CST3": 0.5, "HLA-DMB": 0.5, "HLA-DQA2": 0.8, "GPR183": 0.6, "IRF4": 0.7, "RELB": 0.6, "CD79A": -1.4, "MS4A1": -1.8, "MZB1": -1.6, "S100A8": -1.5, "S100A12": -1.5, "C1QA": -1.2, "C1QC": -1.2, "FCGR3A": -1.0, "CD163": -0.7},
      "out": {"DC2": 1.3}
    },
    {
      "name": "DC2_antigen_presentation",
      "bias": -3.0,
      "genes": {"CD74": 0.8, "HLA-DRA": 0.8, "HLA-DRB1": 0.7, "HLA-DPA1": 0.7, "HLA-DPB1": 0.7, "HLA-DQA1": 0.7, "HLA-DQB1": 0.7, "HLA-DMA": 0.5, "CIITA": 0.7, "CD83": 0.5, "CST3": 0.6, "CD79A": -1.5, "MS4A1": -1.5, "IGHM": -0.8, "IGKC": -0.8, "IGLC2": -0.8, "MZB1": -1.5, "C1QA": -0.6, "S100A8": -0.6},
      "out": {"DC2": 0.8, "Intermediate macrophages": 0.15, "Classical monocytes": -0.25, "Nonclassical monocytes": -0.25}
    },
    {
      "name": "Erythrophagocytic_heme_recycling",
      "bias": -1.6,
      "genes": {"HMOX1": 3.0, "SLC40A1": 3.0, "CD163": 1.3, "BLVRB": 1.4, "SLC25A37": 1.2, "CD5L": 1.6, "SELENOP": 1.1, "FTL": 0.15, "FTH1": 0.15, "HBB": 0.35, "GPNMB": 0.4},
      "out": {"Erythrophagocytic macrophages": 1.4, "Alveolar macrophages": -0.35, "Intermediate macrophages": -0.3}
    },
    {
      "name": "Alveolar_lipid_handling",
      "bias": -1.5,
      "genes": {"FABP4": 4.0, "INHBA": 2.5, "MARCO": 2.0, "MCEMP1": 1.5, "CYP27A1": 1.0, "PLIN2": 0.8, "LPL": 1.2, "GPNMB": 0.8, "NUPR1": 0.8, "CES1": 0.7, "LGALS3": 0.5, "SPP1": 0.8, "CCL18": 0.6},
      "out": {"Alveolar macrophages": 1.3, "Erythrophagocytic macrophages": -0.2, "Intermediate macrophages": -0.2}
    },
    {
      "name": "Intermediate_macrophage_program",
      "bias": -1.0,
      "genes": {"MRC1": 1.5, "STAB1": 1.2, "SELENOP": 1.0, "C1QC": 0.6, "APOE": 0.5, "FCGRT": 0.5, "RNASE1": 0.8, "DAB2": 0.9, "MSR1": 0.6, "CCL18": 0.6, "IFI30": 0.4, "VSIG4": 0.8, "GPNMB": 0.5, "HMOX1": -1.5, "FABP4": -2.0, "INHBA": -1.5, "SLC40A1": -1.7},
      "out": {"Intermediate macrophages": 0.85}
    },
    {
      "name": "NK_CD16_maturation",
      "bias": -1.5,
      "genes": {"FCGR3A": 3.0, "FGFBP2": 3.0, "SPON2": 1.2, "S1PR5": 1.0, "CX3CR1": 1.0, "GZMH": 0.7, "PRF1": 0.5, "ADGRG1": 0.8, "KLRF1": 0.6, "GZMM": 0.5},
      "out": {"NK_CD16+": 1.2, "NK_CD56bright_CD16-": -0.6}
    },
    {
      "name": "NK_CD56bright_program",
      "bias": -1.6,
      "genes": {"XCL1": 2.2, "XCL2": 2.2, "GZMK": 1.5, "KLRC1": 1.2, "KLRB1": 0.7, "IL2RB": 0.8, "CD7": 0.4, "SELL": 0.7, "TCF7": 0.7, "CCL3": 0.4, "CCL4": 0.4, "FCGR3A": -1.5, "FGFBP2": -1.5, "GZMH": -0.7},
      "out": {"NK_CD56bright_CD16-": 1.3, "NK_CD16+": -0.2}
    },
    {
      "name": "Innate_adaptors_in_cytotoxic_cells",
      "bias": -2.5,
      "genes": {"TYROBP": 1.5, "FCER1G": 1.5, "SH2D1B": 1.5, "KLRD1": 0.8, "GNLY": 0.8, "NKG7": 0.5, "LYZ": -1.5, "C1QA": -1.5, "CD3D": -1.0, "CD3E": -1.0, "TRAC": -1.0, "TRBC2": -0.8, "CD8B": -0.8},
      "out": {"NK_CD16+": 1.0, "NK_CD56bright_CD16-": 1.0, "Tem/emra_CD8": -0.8, "Trm/em_CD8": -0.7, "Trm_gut_CD8": -0.6, "Trm_Th1/Th17": -0.4, "Teffector/EM_CD4": -0.4, "Tregs": -0.4, "Tfh": -0.4}
    },
    {
      "name": "CD8_identity",
      "bias": -0.4,
      "genes": {"CD8B": 2.6, "CD8A": 1.8, "LINC02446": 2.0, "RUNX3": 0.5, "CCL5": 0.3},
      "out": {"Trm_gut_CD8": 1.15, "Trm/em_CD8": 1.15, "Tem/emra_CD8": 1.15, "Tnaive/CM_CD8": 1.3, "Trm_Th1/Th17": -0.65, "Tregs": -0.65, "Teffector/EM_CD4": -0.65, "Tfh": -0.65, "Tnaive/CM_CD4": -0.65, "Tnaive/CM_CD4_activated": -0.9}
    },
    {
      "name": "Helper_T_context",
      "bias": -0.8,
      "genes": {"IL7R": 1.0, "LTB": 0.6, "AQP3": 0.8, "GPR183": 0.6, "IL6ST": 0.5, "TRAT1": 0.4, "CD8A": -1.2, "CD8B": -2.0, "LINC02446": -1.2, "NKG7": -0.8, "CCL5": -0.6},
      "out": {"Trm_Th1/Th17": 0.45, "Tregs": 0.25, "Teffector/EM_CD4": 0.5, "Tfh": 0.45, "Tnaive/CM_CD4": 0.4, "Tnaive/CM_CD4_activated": 0.4}
    },
    {
      "name": "Naive_central_memory_T_program",
      "bias": -1.4,
      "genes": {"TCF7": 1.5, "LEF1": 1.5, "CCR7": 1.8, "SELL": 1.0, "LTB": 0.6, "IL7R": 0.5, "NOSIP": 0.4, "PIK3IP1": 0.7, "SATB1": 0.4, "BACH2": 0.5, "TXNIP": 0.3, "KLF2": 0.4, "CCL5": -0.7, "NKG7": -0.8, "GZMB": -1.0, "FGFBP2": -1.0, "CTLA4": -0.5},
      "out": {"Tnaive/CM_CD4": 1.05, "Tnaive/CM_CD8": 1.05, "Tnaive/CM_CD4_activated": 1.0, "Teffector/EM_CD4": -0.35, "Trm_Th1/Th17": -0.45, "Trm_gut_CD8": -0.5, "Trm/em_CD8": -0.45, "Tem/emra_CD8": -0.7, "Tregs": -0.2, "Tfh": -0.2}
    },
    {
      "name": "Naive_T_coexpression",
      "bias": -1.7,
      "genes": {"TCF7": 1.1, "LEF1": 1.1, "CCR7": 1.2, "SELL": 0.8, "PIK3IP1": 0.7, "NOSIP": 0.4, "KLF2": 0.3, "LTB": 0.3, "S100A4": -0.4, "CCL5": -0.8, "NKG7": -0.8},
      "out": {"Tnaive/CM_CD4": 0.9, "Tnaive/CM_CD8": 0.9, "Tnaive/CM_CD4_activated": 0.85, "Teffector/EM_CD4": -0.2, "Trm_Th1/Th17": -0.25, "Trm_gut_CD8": -0.3, "Trm/em_CD8": -0.25, "Tem/emra_CD8": -0.35}
    },
    {
      "name": "T_cytotoxic_program",
      "bias": -1.3,
      "genes": {"CCL5": 1.2, "NKG7": 1.2, "CST7": 0.8, "CTSW": 0.8, "GZMA": 0.7, "PRF1": 0.9, "GZMK": 0.6, "GZMH": 0.8},
      "out": {"Trm/em_CD8": 0.85, "Trm_gut_CD8": 0.65, "Tem/emra_CD8": 0.85, "Teffector/EM_CD4": 0.2, "Trm_Th1/Th17": -0.15, "Tnaive/CM_CD4": -0.65, "Tnaive/CM_CD8": -0.65, "Tnaive/CM_CD4_activated": -0.65, "Tfh": -0.3, "Tregs": -0.2, "NK_CD16+": 0.25, "NK_CD56bright_CD16-": 0.2}
    },
    {
      "name": "Terminal_cytotoxic_effector",
      "bias": -1.7,
      "genes": {"FGFBP2": 3.0, "GZMB": 1.4, "GZMH": 1.0, "PRF1": 0.6, "GNLY": 1.0, "CX3CR1": 1.1, "KLRG1": 0.7, "ADGRG1": 0.6, "SPON2": 0.7, "S1PR5": 0.8, "KLRD1": 0.6, "FCGR3A": 1.0, "HOPX": 0.5},
      "out": {"Tem/emra_CD8": 1.15, "Trm/em_CD8": -0.25, "Trm_gut_CD8": -0.35, "Teffector/EM_CD4": -0.2, "Trm_Th1/Th17": -0.2, "Tnaive/CM_CD4": -0.4, "Tnaive/CM_CD8": -0.4, "Tnaive/CM_CD4_activated": -0.4, "NK_CD16+": 0.55, "NK_CD56bright_CD16-": -0.1}
    },
    {
      "name": "GZMK_T_effector_memory",
      "bias": -1.0,
      "genes": {"GZMK": 2.0, "GZMA": 0.8, "CCL5": 0.6, "CD69": 0.7, "CD27": 0.5, "IL7R": 0.4, "LTB": 0.3, "ITGB1": 0.4, "FGFBP2": -1.5, "GZMB": -0.6},
      "out": {"Trm/em_CD8": 1.05, "Teffector/EM_CD4": 0.2, "Trm_gut_CD8": -0.15, "Tem/emra_CD8": -0.25}
    },
    {
      "name": "CD4_effector_memory",
      "bias": -1.4,
      "genes": {"S100A4": 1.2, "S100A6": 0.4, "IL7R": 1.0, "GZMK": 1.1, "ANXA1": 0.6, "LGALS1": 0.6, "CD44": 0.6, "IL32": 0.5, "AQP3": 0.7, "KLRB1": 0.3, "ITGB1": 0.5, "CCL4": 0.4, "CCR7": -1.0, "LEF1": -1.0, "TCF7": -1.0, "FGFBP2": -1.5, "NKG7": -0.5},
      "out": {"Teffector/EM_CD4": 1.0, "Trm_Th1/Th17": 0.25, "Tfh": 0.15, "Tregs": 0.1, "Tnaive/CM_CD4": -0.3, "Tnaive/CM_CD8": -0.3, "Tnaive/CM_CD4_activated": -0.35}
    },
    {
      "name": "Tissue_resident_T_program",
      "bias": -1.2,
      "genes": {"CD69": 1.4, "RGS1": 1.0, "CXCR4": 0.3, "ITGA4": 0.4, "CD44": 0.4, "DUSP2": 0.4, "CREM": 0.4, "BHLHE40": 0.7, "HOPX": 0.6, "RGS2": 0.3, "TCF7": -1.0, "LEF1": -1.0, "CCR7": -1.0},
      "out": {"Trm_Th1/Th17": 0.65, "Trm_gut_CD8": 0.9, "Trm/em_CD8": 0.9, "Teffector/EM_CD4": 0.2, "Tregs": 0.15, "Tfh": 0.1, "Tem/emra_CD8": -0.5, "Tnaive/CM_CD4": -0.2, "Tnaive/CM_CD8": -0.2}
    },
    {
      "name": "Gut_CD8_IEL_program",
      "bias": -2.4,
      "genes": {"CD160": 2.6, "KLRC1": 1.3, "KLRC2": 1.1, "KLRB1": 1.1, "LGALS3": 1.0, "FABP5": 0.8, "ITGA6": 0.8, "HOPX": 0.8, "CD69": 0.6, "RGS1": 0.6, "ID3": 0.4, "FGFBP2": -1.6, "GZMK": -0.7, "CCR7": -0.8, "LEF1": -0.8},
      "out": {"Trm_gut_CD8": 1.2, "Trm/em_CD8": -0.15}
    },
    {
      "name": "Gut_CD8_resident_coexpression",
      "bias": -2.2,
      "genes": {"CD160": 1.8, "KLRC1": 1.0, "KLRB1": 0.5, "LGALS3": 0.5, "CD69": 0.8, "RGS1": 0.7, "HOPX": 0.5, "CD8A": 0.7, "CD8B": 0.7, "FABP5": 0.5, "FGFBP2": -1.4, "GZMK": -0.7, "TCF7": -1.0, "CCR7": -0.8},
      "out": {"Trm_gut_CD8": 1.4, "Tem/emra_CD8": -0.2}
    },
    {
      "name": "Th17_like_helper_program",
      "bias": -1.8,
      "genes": {"KLRB1": 2.4, "RORA": 1.5, "AQP3": 1.0, "CCL20": 3.0, "IL7R": 0.7, "RGS1": 0.6, "BHLHE40": 0.7, "CD69": 0.6, "IFNG": 0.8, "TNF": 0.5, "GPR65": 0.5, "AHR": 1.0, "FOSL2": 0.3, "GNLY": -1.0, "FGFBP2": -1.5, "TCF7": -1.0, "LEF1": -1.0},
      "out": {"Trm_Th1/Th17": 1.15, "Teffector/EM_CD4": -0.15}
    },
    {
      "name": "Resident_Th1_program",
      "bias": -2.2,
      "genes": {"IFNG": 2.0, "TNF": 0.8, "CCL3": 0.7, "CCL4": 0.6, "BHLHE40": 1.0, "RGS1": 0.8, "CD69": 0.8, "IL7R": 0.5, "GZMK": 0.5, "CD8B": -1.0, "NKG7": -0.6, "FCER1G": -1.5, "CCR7": -0.6},
      "out": {"Trm_Th1/Th17": 0.85, "Teffector/EM_CD4": 0.3, "Trm/em_CD8": 0.15}
    },
    {
      "name": "Th17_residency_coexpression",
      "bias": -2.2,
      "genes": {"KLRB1": 1.6, "RORA": 1.0, "CCL20": 2.0, "CD69": 1.0, "RGS1": 0.8, "AHR": 0.8, "IL7R": 0.4, "TCF7": -1.0, "LEF1": -1.0, "CCR7": -1.0, "CD8B": -0.8, "FGFBP2": -1.2},
      "out": {"Trm_Th1/Th17": 1.2}
    },
    {
      "name": "Regulatory_T_program",
      "bias": -1.2,
      "genes": {"CTLA4": 3.5, "TIGIT": 1.8, "TNFRSF18": 2.8, "TNFRSF4": 1.6, "BATF": 0.7, "DUSP4": 0.8, "MIR155HG": 0.9, "IL32": 0.3, "BCL2": 0.3, "LTB": 0.3},
      "out": {"Tregs": 1.3, "Tfh": -0.1, "Teffector/EM_CD4": -0.2, "Trm_Th1/Th17": -0.25, "Tnaive/CM_CD4": -0.2, "Tnaive/CM_CD4_activated": -0.15}
    },
    {
      "name": "Regulatory_T_coexpression",
      "bias": -2.1,
      "genes": {"CTLA4": 1.6, "TIGIT": 1.2, "TNFRSF18": 1.8, "TNFRSF4": 1.0, "DUSP4": 0.5, "BATF": 0.4, "CXCR5": -0.8},
      "out": {"Tregs": 2.0, "Tfh": -0.2}
    },
    {
      "name": "Follicular_helper_program",
      "bias": -1.4,
      "genes": {"CXCR5": 4.5, "MAF": 2.4, "SH2D2A": 0.7, "CD27": 0.8, "ITM2A": 0.7, "POU2AF1": 0.6, "IL6ST": 0.5, "DUSP4": 0.4, "CD8B": -1.0, "FGFBP2": -1.0, "TNFRSF18": -1.3},
      "out": {"Tfh": 1.25, "Trm_Th1/Th17": -0.15, "Teffector/EM_CD4": -0.1, "Tnaive/CM_CD4": -0.1}
    },
    {
      "name": "Follicular_helper_coexpression",
      "bias": -2.0,
      "genes": {"CXCR5": 2.1, "MAF": 1.5, "CD27": 0.7, "ITM2A": 0.5, "SH2D2A": 0.5, "TRAC": 0.4, "LTB": 0.3, "NKG7": -1.0, "CCL5": -0.6, "TNFRSF18": -1.0, "FGFBP2": -1.2},
      "out": {"Tfh": 1.5}
    },
    {
      "name": "Naive_CD4_activation_positive",
      "bias": -3.4,
      "genes": {"FOS": 0.8, "JUN": 0.7, "JUNB": 0.6, "FOSB": 1.1, "DUSP1": 0.4, "EGR1": 1.1, "IER2": 0.5, "IER3": 0.6, "ZFP36": 0.4, "DUSP2": 0.4, "NR4A1": 0.8, "NR4A2": 0.7, "NR4A3": 0.8, "BTG2": 0.4, "GADD45B": 0.5, "CD69": 0.7, "TNFAIP3": 0.4, "NFKBIA": 0.3, "CD8A": -1.2, "CD8B": -2.0, "LINC02446": -1.5},
      "out": {"Tnaive/CM_CD4_activated": 1.35, "Tnaive/CM_CD4": -0.5}
    },
    {
      "name": "Cancel_activation_outside_naive_context",
      "bias": -3.4,
      "genes": {"FOS": 0.8, "JUN": 0.7, "JUNB": 0.6, "FOSB": 1.1, "DUSP1": 0.4, "EGR1": 1.1, "IER2": 0.5, "IER3": 0.6, "ZFP36": 0.4, "DUSP2": 0.4, "NR4A1": 0.8, "NR4A2": 0.7, "NR4A3": 0.8, "BTG2": 0.4, "GADD45B": 0.5, "CD69": 0.7, "TNFAIP3": 0.4, "NFKBIA": 0.3, "CD8A": -1.2, "CD8B": -2.0, "LINC02446": -1.5, "TCF7": -2.0, "LEF1": -2.0, "CCR7": -2.0, "SELL": -1.0, "PIK3IP1": -1.0, "IL7R": -0.8, "LTB": -0.6},
      "out": {"Tnaive/CM_CD4_activated": -1.35, "Tnaive/CM_CD4": 0.5}
    },
    {
      "name": "Early_activation_in_naive_CD4",
      "bias": -3.4,
      "genes": {"CCR7": 1.0, "TCF7": 1.0, "LEF1": 1.0, "LTB": 0.4, "IL7R": 0.4, "CD69": 1.0, "DUSP2": 0.8, "NR4A1": 1.0, "NR4A2": 1.0, "NR4A3": 1.2, "EGR1": 1.0, "CD8A": -1.3, "CD8B": -2.0, "CCL5": -1.0, "NKG7": -1.0, "CTLA4": -1.0, "MAF": -0.5},
      "out": {"Tnaive/CM_CD4_activated": 0.75, "Tnaive/CM_CD4": -0.2}
    }
  ],
  "type_bias": {
    "Trm_Th1/Th17": -0.6,
    "Trm_gut_CD8": -1.2,
    "Erythrophagocytic macrophages": -0.8,
    "Trm/em_CD8": -0.5,
    "Memory B cells": 0.0,
    "Tregs": -0.8,
    "Naive B cells": 0.1,
    "Plasma cells": 0.3,
    "Teffector/EM_CD4": 0.1,
    "Tem/emra_CD8": -1.0,
    "DC2": -0.4,
    "Tfh": -0.6,
    "Tnaive/CM_CD4": 0.4,
    "Intermediate macrophages": 0.4,
    "Alveolar macrophages": -0.8,
    "NK_CD16+": -0.3,
    "Classical monocytes": 0.0,
    "Nonclassical monocytes": -0.2,
    "Tnaive/CM_CD8": -0.9,
    "ABCs": -0.8,
    "NK_CD56bright_CD16-": 0.0,
    "Tnaive/CM_CD4_activated": -0.9,
    "Plasmablasts": -0.7
  }
}
```