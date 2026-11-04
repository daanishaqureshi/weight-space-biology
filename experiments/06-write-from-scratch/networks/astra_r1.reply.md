I relied on established lineage markers and redundant immune-cell expression programs, with little weight on generic housekeeping genes. ReLU thresholds and caps limit isolated-marker effects and help separate overlapping cytotoxic, antigen-presentation, and secretory programs. These weights are hand-set and untrained.

```json
{
  "units": [
    {
      "name": "T_lineage",
      "bias": 0,
      "genes": {"CD3D": 2.6, "CD3E": 2.6, "CD3G": 2.0, "TRAC": 2.4, "TRBC1": 2.0, "TRBC2": 2.0, "CD247": 0.8},
      "out": {"CD4T": 1, "CD8T": 1, "NK": -0.6}
    },
    {
      "name": "T_lineage_cap",
      "bias": -10,
      "genes": {"CD3D": 2.6, "CD3E": 2.6, "CD3G": 2.0, "TRAC": 2.4, "TRBC1": 2.0, "TRBC2": 2.0, "CD247": 0.8},
      "out": {"CD4T": -1, "CD8T": -1, "NK": 0.6}
    },
    {
      "name": "T_support",
      "bias": 0,
      "genes": {"CD2": 0.8, "LCK": 1.2, "BCL11B": 1.2, "TRAT1": 1.0, "SKAP1": 0.7, "CD6": 0.8, "LAT": 0.5, "GIMAP7": 0.6, "GIMAP4": 0.4, "GIMAP5": 0.4, "GIMAP1": 0.4, "LTB": 0.4, "PTPRCAP": 0.4, "CD7": 0.4, "IL32": 0.4},
      "out": {"CD4T": 1, "CD8T": 1, "NK": -0.08}
    },
    {
      "name": "T_support_cap",
      "bias": -4,
      "genes": {"CD2": 0.8, "LCK": 1.2, "BCL11B": 1.2, "TRAT1": 1.0, "SKAP1": 0.7, "CD6": 0.8, "LAT": 0.5, "GIMAP7": 0.6, "GIMAP4": 0.4, "GIMAP5": 0.4, "GIMAP1": 0.4, "LTB": 0.4, "PTPRCAP": 0.4, "CD7": 0.4, "IL32": 0.4},
      "out": {"CD4T": -1, "CD8T": -1, "NK": 0.08}
    },
    {
      "name": "helper_and_naive_T",
      "bias": 0,
      "genes": {"IL7R": 1.3, "CCR7": 0.5, "TCF7": 0.5, "LEF1": 0.4, "LTB": 0.4, "AQP3": 0.7, "GATA3": 0.6, "RORA": 0.4, "KLRB1": 0.35, "IL4R": 0.4, "CTLA4": 0.5, "TNFRSF4": 0.5, "TNFRSF18": 0.4},
      "out": {"CD4T": 1, "CD8T": 0.3}
    },
    {
      "name": "helper_and_naive_T_cap",
      "bias": -3.5,
      "genes": {"IL7R": 1.3, "CCR7": 0.5, "TCF7": 0.5, "LEF1": 0.4, "LTB": 0.4, "AQP3": 0.7, "GATA3": 0.6, "RORA": 0.4, "KLRB1": 0.35, "IL4R": 0.4, "CTLA4": 0.5, "TNFRSF4": 0.5, "TNFRSF18": 0.4},
      "out": {"CD4T": -1, "CD8T": -0.3}
    },
    {
      "name": "CD8_coreceptors",
      "bias": 0,
      "genes": {"CD8A": 4.8, "CD8B": 6.5},
      "out": {"CD8T": 1, "CD4T": -0.15}
    },
    {
      "name": "cytotoxic_program",
      "bias": 0,
      "genes": {"NKG7": 1.5, "CCL5": 1.2, "CTSW": 0.9, "CST7": 0.8, "PRF1": 1.1, "GZMA": 0.8, "GZMB": 1.0, "GZMH": 0.9, "FGFBP2": 1.0, "GZMM": 0.7, "GZMK": 0.6, "HOPX": 0.4, "CCL4": 0.4},
      "out": {"CD8T": 0.8, "NK": 1, "CD4T": -0.3}
    },
    {
      "name": "cytotoxic_program_cap",
      "bias": -7.5,
      "genes": {"NKG7": 1.5, "CCL5": 1.2, "CTSW": 0.9, "CST7": 0.8, "PRF1": 1.1, "GZMA": 0.8, "GZMB": 1.0, "GZMH": 0.9, "FGFBP2": 1.0, "GZMM": 0.7, "GZMK": 0.6, "HOPX": 0.4, "CCL4": 0.4},
      "out": {"CD8T": -0.8, "NK": -1, "CD4T": 0.3}
    },
    {
      "name": "NK_identity",
      "bias": 0,
      "genes": {"GNLY": 3.0, "KLRD1": 2.5, "KLRF1": 2.5, "KLRC1": 1.4, "KLRC2": 1.6, "KIR3DL1": 2.0, "NCR3": 2.0, "S1PR5": 1.2, "SPON2": 0.8, "SH2D1B": 1.8, "CD160": 1.0, "FGFBP2": 0.8, "XCL1": 1.6, "XCL2": 1.8},
      "out": {"NK": 1, "CD8T": -0.1, "CD4T": -0.3}
    },
    {
      "name": "NK_identity_cap",
      "bias": -10,
      "genes": {"GNLY": 3.0, "KLRD1": 2.5, "KLRF1": 2.5, "KLRC1": 1.4, "KLRC2": 1.6, "KIR3DL1": 2.0, "NCR3": 2.0, "S1PR5": 1.2, "SPON2": 0.8, "SH2D1B": 1.8, "CD160": 1.0, "FGFBP2": 0.8, "XCL1": 1.6, "XCL2": 1.8},
      "out": {"NK": -1, "CD8T": 0.1, "CD4T": 0.3}
    },
    {
      "name": "innate_cytotoxic_gate",
      "bias": -1,
      "genes": {"TYROBP": 1.4, "FCER1G": 1.6, "NKG7": 0.7, "KLRD1": 0.7, "GNLY": 0.7, "HCST": 0.4, "IL2RB": 0.6, "TRAC": -1.2, "CD3D": -1.2, "CD3E": -1.2, "CD3G": -1.0, "CD79A": -0.5, "LYZ": -1.2, "C1QA": -1.0, "C1QB": -1.0, "C1QC": -1.0},
      "out": {"NK": 1.5, "CD8T": -0.2}
    },
    {
      "name": "helper_without_CD8_gate",
      "bias": -0.7,
      "genes": {"IL7R": 0.8, "AQP3": 0.9, "RORA": 0.5, "GATA3": 0.7, "CTLA4": 0.8, "TNFRSF4": 0.6, "TNFRSF18": 0.5, "KLRB1": 0.4, "LTB": 0.2, "CD8A": -2.0, "CD8B": -3.0, "NKG7": -0.7, "PRF1": -0.7, "GNLY": -1.5},
      "out": {"CD4T": 1, "CD8T": -0.15}
    },
    {
      "name": "B_lineage",
      "bias": 0,
      "genes": {"MS4A1": 3.8, "CD79A": 3.0, "CD79B": 2.7, "CD19": 2.6, "CD22": 2.2, "CD72": 1.2, "BLK": 1.0, "BLNK": 1.0, "POU2AF1": 0.8, "POU2F2": 0.4},
      "out": {"B": 1, "Plasma": 0.1, "DC": -0.25, "NK": -0.1, "Monocyte": -0.1, "Macrophage": -0.1}
    },
    {
      "name": "B_lineage_cap",
      "bias": -12,
      "genes": {"MS4A1": 3.8, "CD79A": 3.0, "CD79B": 2.7, "CD19": 2.6, "CD22": 2.2, "CD72": 1.2, "BLK": 1.0, "BLNK": 1.0, "POU2AF1": 0.8, "POU2F2": 0.4},
      "out": {"B": -1, "Plasma": -0.1, "DC": 0.25, "NK": 0.1, "Monocyte": 0.1, "Macrophage": 0.1}
    },
    {
      "name": "mature_B_program",
      "bias": 0,
      "genes": {"TCL1A": 2.0, "FCMR": 1.3, "BANK1": 1.3, "TNFRSF13C": 1.8, "FCER2": 1.8, "CR2": 1.8, "VPREB3": 1.4, "IGHD": 1.6, "IGHM": 0.7, "LINC00926": 0.8, "FAM30A": 0.5, "AFF3": 0.5},
      "out": {"B": 1, "Plasma": -0.1}
    },
    {
      "name": "mature_B_program_cap",
      "bias": -6,
      "genes": {"TCL1A": 2.0, "FCMR": 1.3, "BANK1": 1.3, "TNFRSF13C": 1.8, "FCER2": 1.8, "CR2": 1.8, "VPREB3": 1.4, "IGHD": 1.6, "IGHM": 0.7, "LINC00926": 0.8, "FAM30A": 0.5, "AFF3": 0.5},
      "out": {"B": -1, "Plasma": 0.1}
    },
    {
      "name": "immunoglobulin_constants",
      "bias": 0,
      "genes": {"IGKC": 1.0, "IGLC1": 1.0, "IGLC2": 1.0, "IGLC3": 1.0, "IGHM": 0.8, "IGHD": 0.8, "IGHG1": 1.0, "IGHG2": 1.0, "IGHG3": 1.0, "IGHG4": 1.0, "IGHA1": 1.0, "IGHA2": 1.0},
      "out": {"B": 0.7, "Plasma": 1}
    },
    {
      "name": "immunoglobulin_constants_cap",
      "bias": -3,
      "genes": {"IGKC": 1.0, "IGLC1": 1.0, "IGLC2": 1.0, "IGLC3": 1.0, "IGHM": 0.8, "IGHD": 0.8, "IGHG1": 1.0, "IGHG2": 1.0, "IGHG3": 1.0, "IGHG4": 1.0, "IGHA1": 1.0, "IGHA2": 1.0},
      "out": {"B": -0.7, "Plasma": -1}
    },
    {
      "name": "plasma_identity",
      "bias": 0,
      "genes": {"MZB1": 3.5, "DERL3": 3.5, "JCHAIN": 2.3, "TNFRSF17": 3.5, "SDC1": 2.5, "PRDM1": 1.8, "SLAMF7": 1.2, "IRF4": 0.7, "ELL2": 1.0, "TENT5C": 1.1},
      "out": {"Plasma": 1, "B": -0.3}
    },
    {
      "name": "expanded_secretory_machinery",
      "bias": -2.5,
      "genes": {"XBP1": 1.5, "FKBP11": 1.3, "SSR4": 1.1, "SEC11C": 0.9, "TXNDC5": 1.2, "HSP90B1": 0.6, "HSPA5": 0.5, "SDF2L1": 0.7, "PDIA4": 1.0, "PDIA6": 0.7, "PPIB": 0.4, "P4HB": 0.5, "MANF": 0.4, "DNAJB9": 0.5, "ERLEC1": 0.5, "PRDX4": 0.5, "HERPUD1": 0.4},
      "out": {"Plasma": 0.9}
    },
    {
      "name": "expanded_secretory_machinery_cap",
      "bias": -9.5,
      "genes": {"XBP1": 1.5, "FKBP11": 1.3, "SSR4": 1.1, "SEC11C": 0.9, "TXNDC5": 1.2, "HSP90B1": 0.6, "HSPA5": 0.5, "SDF2L1": 0.7, "PDIA4": 1.0, "PDIA6": 0.7, "PPIB": 0.4, "P4HB": 0.5, "MANF": 0.4, "DNAJB9": 0.5, "ERLEC1": 0.5, "PRDX4": 0.5, "HERPUD1": 0.4},
      "out": {"Plasma": -0.9}
    },
    {
      "name": "plasma_secretory_coherence",
      "bias": -2,
      "genes": {"MZB1": 1.5, "DERL3": 1.5, "JCHAIN": 1.0, "XBP1": 1.0, "FKBP11": 1.0, "SSR4": 1.0, "SEC11C": 0.7, "TNFRSF17": 1.0, "SDC1": 1.0, "IGKC": 0.3, "IGLC2": 0.3, "IGHA1": 0.3, "IGHG1": 0.3, "HLA-DRA": -0.7, "MS4A1": -2.0, "CD79B": -1.0, "TCF4": -2.0, "IL3RA": -2.0, "GZMB": -1.5},
      "out": {"Plasma": 1.2, "B": -0.3}
    },
    {
      "name": "antigen_presentation",
      "bias": 0,
      "genes": {"CD74": 1.0, "HLA-DRA": 1.0, "HLA-DRB1": 0.8, "HLA-DPA1": 0.8, "HLA-DPB1": 0.8, "HLA-DQA1": 0.7, "HLA-DQB1": 0.7, "HLA-DRB5": 0.5, "HLA-DQA2": 0.4, "HLA-DMA": 0.3, "HLA-DMB": 0.3, "CIITA": 0.4, "CTSS": 0.3, "IFI30": 0.2},
      "out": {"B": 0.45, "DC": 0.6, "Macrophage": 0.15, "Monocyte": 0.1}
    },
    {
      "name": "antigen_presentation_cap",
      "bias": -6,
      "genes": {"CD74": 1.0, "HLA-DRA": 1.0, "HLA-DRB1": 0.8, "HLA-DPA1": 0.8, "HLA-DPB1": 0.8, "HLA-DQA1": 0.7, "HLA-DQB1": 0.7, "HLA-DRB5": 0.5, "HLA-DQA2": 0.4, "HLA-DMA": 0.3, "HLA-DMB": 0.3, "CIITA": 0.4, "CTSS": 0.3, "IFI30": 0.2},
      "out": {"B": -0.45, "DC": -0.6, "Macrophage": -0.15, "Monocyte": -0.1}
    },
    {
      "name": "dense_MHC_II",
      "bias": -3.8,
      "genes": {"CD74": 1, "HLA-DRA": 1, "HLA-DRB1": 1, "HLA-DPA1": 1, "HLA-DPB1": 1, "HLA-DQA1": 1, "HLA-DQB1": 1, "HLA-DRB5": 1, "HLA-DQA2": 1},
      "out": {"DC": 0.9, "B": 0.15, "Macrophage": 0.1}
    },
    {
      "name": "conventional_DC2_identity",
      "bias": 0,
      "genes": {"CD1C": 4.5, "CLEC10A": 3.8, "THBD": 1.5},
      "out": {"DC": 1, "B": -0.1, "Monocyte": -0.15, "Macrophage": -0.1}
    },
    {
      "name": "DC_processing_gate",
      "bias": -0.7,
      "genes": {"CST3": 0.8, "IRF8": 0.8, "DNASE1L3": 1.6, "CPVL": 0.6, "GPR183": 0.7, "ITGAX": 0.5, "FCGR2A": 0.4, "LY86": 0.6, "HLA-DMB": 0.5, "CD74": 0.4, "LYZ": 0.3, "LGMN": 0.6, "LGALS2": 0.5, "TMEM176A": 0.7, "TMEM176B": 0.7, "AIF1": 0.2, "CTSS": 0.3, "SPI1": 0.3, "CD79A": -1.0, "MS4A1": -2.0, "CD3D": -1.0, "CD3E": -1.0, "C1QA": -1.0, "C1QB": -1.0, "C1QC": -1.0, "S100A8": -0.8, "S100A9": -0.8, "FCN1": -1.0},
      "out": {"DC": 0.9}
    },
    {
      "name": "conventional_DC1_support",
      "bias": -1.2,
      "genes": {"DNASE1L3": 2.2, "IRF8": 1.2, "ID2": 0.5, "HLA-DPA1": 0.6, "HLA-DPB1": 0.6, "CPVL": 0.4, "CST3": 0.4, "MS4A1": -2.0, "CD79A": -1.0, "C1QA": -0.9, "C1QB": -0.9, "C1QC": -0.9, "MRC1": -0.7, "CD163": -0.7, "APOE": -0.8, "NKG7": -1.0, "GNLY": -1.5, "FCN1": -0.8, "S100A8": -0.6, "S100A9": -0.6},
      "out": {"DC": 1.1}
    },
    {
      "name": "mature_DC_gate",
      "bias": -1,
      "genes": {"LAMP3": 3.0, "FSCN1": 2.5, "CCL17": 2.0, "IDO1": 1.5, "CCR7": 0.7, "CD83": 0.5, "RELB": 0.3, "NFKB2": 0.3, "HLA-DRA": 0.3, "CD74": 0.3, "MS4A1": -1.5, "CD79A": -1.0, "CD3D": -1.0, "CD3E": -1.0, "S100A8": -0.8, "S100A9": -0.8, "C1QA": -0.7, "C1QB": -0.7, "C1QC": -0.7},
      "out": {"DC": 1.4}
    },
    {
      "name": "plasmacytoid_DC_gate",
      "bias": -1,
      "genes": {"GZMB": 2.5, "TCF4": 3.0, "IL3RA": 3.0, "JCHAIN": 0.8, "ITM2C": 0.8, "IRF8": 0.7, "SPIB": 0.7, "BCL11A": 0.7, "NKG7": -3.0, "PRF1": -2.0, "GNLY": -3.0, "CD3D": -2.0, "CD3E": -2.0, "TRAC": -1.5, "CD79A": -1.0, "MS4A1": -3.0, "TNFRSF17": -2.0, "SDC1": -2.0},
      "out": {"DC": 1.5, "Plasma": -0.6, "NK": -0.4}
    },
    {
      "name": "plasmacytoid_DC_coherence",
      "bias": -1.5,
      "genes": {"JCHAIN": 1.0, "GZMB": 1.0, "TCF4": 0.4, "IL3RA": 0.4, "NKG7": -1.5, "PRF1": -1.0, "GNLY": -1.5, "CD3D": -1.0, "CD3E": -1.0, "TNFRSF17": -1.0, "SDC1": -1.0},
      "out": {"DC": 6, "Plasma": -3, "NK": -1}
    },
    {
      "name": "myeloid_backbone",
      "bias": 0,
      "genes": {"LYZ": 1.3, "TYROBP": 0.9, "FCER1G": 0.8, "AIF1": 0.8, "LST1": 0.8, "CTSS": 0.6, "CST3": 0.7, "LGALS3": 0.5, "SPI1": 0.6, "CYBB": 0.4, "LAPTM5": 0.2},
      "out": {"Monocyte": 1, "Macrophage": 1, "DC": 0.35, "NK": 0.05, "B": -0.1, "CD4T": -0.2, "CD8T": -0.15, "Plasma": -0.1}
    },
    {
      "name": "myeloid_backbone_cap",
      "bias": -6,
      "genes": {"LYZ": 1.3, "TYROBP": 0.9, "FCER1G": 0.8, "AIF1": 0.8, "LST1": 0.8, "CTSS": 0.6, "CST3": 0.7, "LGALS3": 0.5, "SPI1": 0.6, "CYBB": 0.4, "LAPTM5": 0.2},
      "out": {"Monocyte": -1, "Macrophage": -1, "DC": -0.35, "NK": -0.05, "B": 0.1, "CD4T": 0.2, "CD8T": 0.15, "Plasma": 0.1}
    },
    {
      "name": "classical_monocyte_identity",
      "bias": 0,
      "genes": {"FCN1": 3.0, "S100A8": 1.9, "S100A9": 1.9, "S100A12": 2.8, "VCAN": 2.5, "RETN": 2.2},
      "out": {"Monocyte": 1, "Macrophage": -0.2, "DC": -0.3}
    },
    {
      "name": "classical_monocyte_identity_cap",
      "bias": -10,
      "genes": {"FCN1": 3.0, "S100A8": 1.9, "S100A9": 1.9, "S100A12": 2.8, "VCAN": 2.5, "RETN": 2.2},
      "out": {"Monocyte": -1, "Macrophage": 0.2, "DC": 0.3}
    },
    {
      "name": "monocyte_receptors",
      "bias": 0,
      "genes": {"CD14": 1.0, "C5AR1": 1.5, "FPR1": 1.7, "CD300E": 2.2, "LILRA5": 2.0, "TREM1": 1.6, "CSF3R": 1.6, "MCEMP1": 1.5, "LILRB2": 0.7, "MNDA": 1.4, "PLAUR": 0.5},
      "out": {"Monocyte": 1, "Macrophage": 0.15, "DC": -0.15}
    },
    {
      "name": "nonclassical_monocyte_gate",
      "bias": -1.5,
      "genes": {"FCGR3A": 1.5, "MS4A7": 1.5, "LST1": 1.0, "IFITM3": 0.7, "LILRB1": 1.0, "MNDA": 1.2, "SERPINA1": 0.7, "SAT1": 0.3, "AIF1": 0.5, "TYMP": 0.5, "GNLY": -2.0, "NKG7": -1.2, "C1QA": -0.7, "C1QB": -0.7, "C1QC": -0.7, "APOE": -0.5, "MARCO": -1.5, "VSIG4": -1.5, "MRC1": -0.7},
      "out": {"Monocyte": 1.1, "Macrophage": 0.1}
    },
    {
      "name": "inflammatory_myeloid_support",
      "bias": -1,
      "genes": {"IL1B": 1.0, "CXCL8": 1.0, "CXCL2": 0.7, "CXCL3": 0.7, "EREG": 1.0, "SLC2A3": 0.5, "NLRP3": 0.5, "NFKBIZ": 0.4, "NAMPT": 0.3, "S100A12": 0.5, "FCN1": 0.5, "S100A8": 0.4, "S100A9": 0.4},
      "out": {"Monocyte": 0.7, "Macrophage": 0.25, "DC": 0.1}
    },
    {
      "name": "resident_macrophage_identity",
      "bias": 0,
      "genes": {"C1QA": 3.0, "C1QB": 3.0, "C1QC": 3.0, "APOE": 2.0, "APOC1": 2.0, "VSIG4": 3.0, "MARCO": 3.0, "CD5L": 3.0},
      "out": {"Macrophage": 1, "Monocyte": -0.2, "DC": -0.25}
    },
    {
      "name": "resident_macrophage_identity_cap",
      "bias": -14,
      "genes": {"C1QA": 3.0, "C1QB": 3.0, "C1QC": 3.0, "APOE": 2.0, "APOC1": 2.0, "VSIG4": 3.0, "MARCO": 3.0, "CD5L": 3.0},
      "out": {"Macrophage": -1, "Monocyte": 0.2, "DC": 0.25}
    },
    {
      "name": "macrophage_scavenging",
      "bias": 0,
      "genes": {"MRC1": 2.3, "CD163": 2.0, "MSR1": 2.0, "STAB1": 2.0, "CCL18": 2.0, "SELENOP": 1.7, "RNASE1": 1.7, "MAFB": 0.8, "DAB2": 1.2, "CSF1R": 0.7, "FGL2": 0.5},
      "out": {"Macrophage": 1, "Monocyte": -0.1, "DC": -0.1}
    },
    {
      "name": "macrophage_lipid_and_remodeling",
      "bias": 0,
      "genes": {"LPL": 1.8, "FABP4": 2.8, "GPNMB": 2.0, "SPP1": 2.0, "APOC2": 1.5, "SLC40A1": 1.8, "ABCA1": 1.0, "CYP27A1": 1.2, "CD36": 1.1, "HMOX1": 0.8, "PLIN2": 0.6, "FABP5": 0.4, "LIPA": 0.5},
      "out": {"Macrophage": 1, "Monocyte": -0.05, "DC": -0.1}
    },
    {
      "name": "phagolysosomal_expansion",
      "bias": -1.2,
      "genes": {"CD68": 1.0, "CTSD": 0.6, "CTSB": 0.5, "CTSZ": 0.5, "CTSL": 0.5, "ACP5": 0.8, "LGMN": 0.7, "ASAH1": 0.6, "NPC2": 0.5, "PSAP": 0.4, "HEXB": 0.5, "ATP6V0D1": 0.3, "GRN": 0.4, "CSTA": 0.3, "CREG1": 0.3},
      "out": {"Macrophage": 0.8, "Monocyte": 0.25, "DC": 0.2}
    },
    {
      "name": "tissue_macrophage_coherence",
      "bias": -2.2,
      "genes": {"C1QA": 1.0, "C1QB": 1.0, "C1QC": 1.0, "MRC1": 1.0, "CD163": 1.0, "APOE": 1.0, "APOC1": 1.0, "MARCO": 1.0, "VSIG4": 1.0, "GPNMB": 1.0, "LPL": 1.0, "SELENOP": 1.0, "SLC40A1": 1.0, "CCL18": 1.0, "FCN1": -1.0, "S100A8": -0.5, "S100A9": -0.5},
      "out": {"Macrophage": 0.8, "Monocyte": -0.3, "DC": -0.2}
    },
    {
      "name": "B_lineage_coherence",
      "bias": -1.5,
      "genes": {"CD79A": 1, "MS4A1": 1, "CD79B": 1, "CD19": 1, "CD22": 1, "CD72": 1},
      "out": {"B": 1.5, "DC": -0.7, "Plasma": -0.3}
    },
    {
      "name": "T_lineage_coherence",
      "bias": -1.5,
      "genes": {"CD3D": 1.0, "CD3E": 1.0, "TRAC": 1.0, "CD3G": 1.0, "TRBC1": 0.8, "TRBC2": 0.8},
      "out": {"CD4T": 0.5, "CD8T": 0.5, "NK": -1.2, "Monocyte": -0.2, "Macrophage": -0.2, "DC": -0.2}
    }
  ],
  "type_bias": {
    "B": 0,
    "Plasma": -1.5,
    "CD4T": 0.4,
    "CD8T": -0.4,
    "NK": -0.8,
    "Monocyte": 0,
    "Macrophage": -0.5,
    "DC": -0.5
  }
}
```