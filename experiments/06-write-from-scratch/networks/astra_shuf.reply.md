I relied on canonical lineage markers, plasma-cell secretory programs, dendritic-cell subsets, and contrasts between T-cell and NK cytotoxic programs. Paired ReLU units cap redundant evidence, while inhibitory weights address shared markers. These weights are hand-specified, without training or validation.

```json
{
  "units": [
    {
      "name": "B_receptor",
      "bias": 0,
      "genes": {"MS4A1": 1.4, "CD79A": 1.2, "CD79B": 1, "CD19": 1.2, "CD22": 1.1, "CD72": 0.7, "CD37": 0.25},
      "out": {"B": 2.3, "Plasma": 0.9, "CD4T": -0.4, "CD8T": -0.4, "NK": -0.4, "Monocyte": -0.5, "Macrophage": -0.5, "DC": -0.45}
    },
    {
      "name": "B_receptor_cap",
      "bias": -3.2,
      "genes": {"MS4A1": 1.4, "CD79A": 1.2, "CD79B": 1, "CD19": 1.2, "CD22": 1.1, "CD72": 0.7, "CD37": 0.25},
      "out": {"B": -2.3, "Plasma": -0.9, "CD4T": 0.4, "CD8T": 0.4, "NK": 0.4, "Monocyte": 0.5, "Macrophage": 0.5, "DC": 0.45}
    },
    {
      "name": "B_identity",
      "bias": 0,
      "genes": {"BANK1": 1, "BLK": 1, "BLNK": 0.8, "POU2AF1": 0.8, "POU2F2": 0.6, "SPIB": 0.6, "TCL1A": 1, "FCRLA": 0.8, "TNFRSF13C": 1, "FCMR": 0.7, "IGHD": 0.8, "IGHM": 0.35, "FCER2": 0.7, "CR2": 0.7, "FCRL5": 0.5, "BACH2": 0.4, "LINC00926": 0.5, "VPREB3": 0.8, "NIBAN3": 0.5, "FAM30A": 0.6},
      "out": {"B": 1.1, "Plasma": 0.15, "DC": -0.2}
    },
    {
      "name": "B_identity_cap",
      "bias": -2.5,
      "genes": {"BANK1": 1, "BLK": 1, "BLNK": 0.8, "POU2AF1": 0.8, "POU2F2": 0.6, "SPIB": 0.6, "TCL1A": 1, "FCRLA": 0.8, "TNFRSF13C": 1, "FCMR": 0.7, "IGHD": 0.8, "IGHM": 0.35, "FCER2": 0.7, "CR2": 0.7, "FCRL5": 0.5, "BACH2": 0.4, "LINC00926": 0.5, "VPREB3": 0.8, "NIBAN3": 0.5, "FAM30A": 0.6},
      "out": {"B": -1.1, "Plasma": -0.15, "DC": 0.2}
    },
    {
      "name": "immunoglobulin",
      "bias": 0,
      "genes": {"IGKC": 0.8, "IGLC1": 0.8, "IGLC2": 0.8, "IGLC3": 0.8, "IGHM": 0.5, "IGHD": 0.5, "IGHG1": 0.8, "IGHG2": 0.8, "IGHG3": 0.8, "IGHG4": 0.8, "IGHA1": 0.8, "IGHA2": 0.8},
      "out": {"B": 1, "Plasma": 1.1}
    },
    {
      "name": "immunoglobulin_cap",
      "bias": -2.5,
      "genes": {"IGKC": 0.8, "IGLC1": 0.8, "IGLC2": 0.8, "IGLC3": 0.8, "IGHM": 0.5, "IGHD": 0.5, "IGHG1": 0.8, "IGHG2": 0.8, "IGHG3": 0.8, "IGHG4": 0.8, "IGHA1": 0.8, "IGHA2": 0.8},
      "out": {"B": -1, "Plasma": -1.1}
    },
    {
      "name": "plasma_identity",
      "bias": 0,
      "genes": {"MZB1": 1.2, "JCHAIN": 0.9, "DERL3": 1.4, "TNFRSF17": 1.5, "SDC1": 1.2, "TENT5C": 0.9, "ELL2": 1.1, "PRDM1": 0.5, "SLAMF7": 0.4, "FKBP11": 0.5, "XBP1": 0.5, "SEC11C": 0.3},
      "out": {"Plasma": 2, "B": -0.5, "CD4T": -0.4, "CD8T": -0.4, "NK": -0.3, "Monocyte": -0.3, "Macrophage": -0.3, "DC": -0.15}
    },
    {
      "name": "plasma_identity_cap",
      "bias": -4.5,
      "genes": {"MZB1": 1.2, "JCHAIN": 0.9, "DERL3": 1.4, "TNFRSF17": 1.5, "SDC1": 1.2, "TENT5C": 0.9, "ELL2": 1.1, "PRDM1": 0.5, "SLAMF7": 0.4, "FKBP11": 0.5, "XBP1": 0.5, "SEC11C": 0.3},
      "out": {"Plasma": -2, "B": 0.5, "CD4T": 0.4, "CD8T": 0.4, "NK": 0.3, "Monocyte": 0.3, "Macrophage": 0.3, "DC": 0.15}
    },
    {
      "name": "secretory_program",
      "bias": -2.4,
      "genes": {"XBP1": 1, "MZB1": 0.8, "FKBP11": 0.8, "DERL3": 0.8, "TXNDC5": 0.6, "SSR4": 0.5, "SEC11C": 0.5, "HSP90B1": 0.4, "HSPA5": 0.35, "PDIA4": 0.4, "SPCS3": 0.35, "CRELD2": 0.5, "ERLEC1": 0.3, "PDIA6": 0.3},
      "out": {"Plasma": 1.2}
    },
    {
      "name": "secretory_program_cap",
      "bias": -5,
      "genes": {"XBP1": 1, "MZB1": 0.8, "FKBP11": 0.8, "DERL3": 0.8, "TXNDC5": 0.6, "SSR4": 0.5, "SEC11C": 0.5, "HSP90B1": 0.4, "HSPA5": 0.35, "PDIA4": 0.4, "SPCS3": 0.35, "CRELD2": 0.5, "ERLEC1": 0.3, "PDIA6": 0.3},
      "out": {"Plasma": -1.2}
    },
    {
      "name": "switched_secretory",
      "bias": -1.8,
      "genes": {"IGHG1": 1, "IGHG2": 1, "IGHG3": 1, "IGHG4": 1, "IGHA1": 1, "IGHA2": 1, "MZB1": 0.65, "JCHAIN": 0.65, "DERL3": 0.9, "FKBP11": 0.6, "XBP1": 0.6, "TNFRSF17": 0.5, "SDC1": 0.5},
      "out": {"Plasma": 1, "B": -0.1}
    },
    {
      "name": "switched_secretory_cap",
      "bias": -4.8,
      "genes": {"IGHG1": 1, "IGHG2": 1, "IGHG3": 1, "IGHG4": 1, "IGHA1": 1, "IGHA2": 1, "MZB1": 0.65, "JCHAIN": 0.65, "DERL3": 0.9, "FKBP11": 0.6, "XBP1": 0.6, "TNFRSF17": 0.5, "SDC1": 0.5},
      "out": {"Plasma": -1, "B": 0.1}
    },
    {
      "name": "T_identity",
      "bias": 0,
      "genes": {"CD3D": 1.2, "CD3E": 1.2, "CD3G": 1.2, "TRAC": 1.3, "TRBC1": 1.1, "TRBC2": 1.1, "BCL11B": 0.8, "TRAT1": 0.8, "SKAP1": 0.6, "CD6": 0.8},
      "out": {"CD4T": 2, "CD8T": 2, "NK": -1, "B": -0.4, "Plasma": -0.4, "Monocyte": -0.5, "Macrophage": -0.5, "DC": -0.5}
    },
    {
      "name": "T_identity_cap",
      "bias": -4,
      "genes": {"CD3D": 1.2, "CD3E": 1.2, "CD3G": 1.2, "TRAC": 1.3, "TRBC1": 1.1, "TRBC2": 1.1, "BCL11B": 0.8, "TRAT1": 0.8, "SKAP1": 0.6, "CD6": 0.8},
      "out": {"CD4T": -2, "CD8T": -2, "NK": 1, "B": 0.4, "Plasma": 0.4, "Monocyte": 0.5, "Macrophage": 0.5, "DC": 0.5}
    },
    {
      "name": "TCR_presence",
      "bias": 0,
      "genes": {"CD3D": 1, "CD3E": 1, "CD3G": 1, "TRAC": 1, "TRBC1": 1, "TRBC2": 1},
      "out": {"CD4T": 1.2, "CD8T": 1.2, "NK": -1}
    },
    {
      "name": "TCR_presence_cap",
      "bias": -1,
      "genes": {"CD3D": 1, "CD3E": 1, "CD3G": 1, "TRAC": 1, "TRBC1": 1, "TRBC2": 1},
      "out": {"CD4T": -1.2, "CD8T": -1.2, "NK": 1}
    },
    {
      "name": "T_support",
      "bias": 0,
      "genes": {"GIMAP7": 0.9, "GIMAP4": 0.6, "GIMAP5": 0.6, "GIMAP1": 0.5, "LTB": 0.4, "IL32": 0.4, "CD2": 0.6, "LCK": 0.6, "PTPRCAP": 0.5, "ETS1": 0.3, "CD7": 0.3, "LEF1": 0.4, "TCF7": 0.4},
      "out": {"CD4T": 0.9, "CD8T": 0.9, "NK": 0.2, "Monocyte": -0.25, "Macrophage": -0.25, "DC": -0.15}
    },
    {
      "name": "T_support_cap",
      "bias": -3,
      "genes": {"GIMAP7": 0.9, "GIMAP4": 0.6, "GIMAP5": 0.6, "GIMAP1": 0.5, "LTB": 0.4, "IL32": 0.4, "CD2": 0.6, "LCK": 0.6, "PTPRCAP": 0.5, "ETS1": 0.3, "CD7": 0.3, "LEF1": 0.4, "TCF7": 0.4},
      "out": {"CD4T": -0.9, "CD8T": -0.9, "NK": -0.2, "Monocyte": 0.25, "Macrophage": 0.25, "DC": 0.15}
    },
    {
      "name": "CD4_support",
      "bias": 0,
      "genes": {"IL7R": 1.5, "AQP3": 1.2, "GATA3": 1.2, "IL4R": 0.8, "KLRB1": 0.7, "RORA": 0.4, "CCR7": 0.5, "LTB": 0.3, "TCF7": 0.3, "LEF1": 0.3, "NOSIP": 0.2, "PIK3IP1": 0.3},
      "out": {"CD4T": 0.95, "CD8T": 0.15}
    },
    {
      "name": "CD4_support_cap",
      "bias": -3.5,
      "genes": {"IL7R": 1.5, "AQP3": 1.2, "GATA3": 1.2, "IL4R": 0.8, "KLRB1": 0.7, "RORA": 0.4, "CCR7": 0.5, "LTB": 0.3, "TCF7": 0.3, "LEF1": 0.3, "NOSIP": 0.2, "PIK3IP1": 0.3},
      "out": {"CD4T": -0.95, "CD8T": -0.15}
    },
    {
      "name": "CD8_coreceptor",
      "bias": 0,
      "genes": {"CD8A": 1, "CD8B": 1.4},
      "out": {"CD8T": 4, "CD4T": -1.2, "NK": 0.1}
    },
    {
      "name": "cytotoxic_program",
      "bias": 0,
      "genes": {"CCL5": 1.2, "NKG7": 1, "GZMK": 0.65, "GZMA": 0.6, "GZMH": 0.8, "CTSW": 0.6, "PRF1": 0.7, "GZMB": 0.65, "FGFBP2": 0.7, "GNLY": 0.8, "CST7": 0.5, "HOPX": 0.4, "CCL4": 0.35},
      "out": {"CD8T": 0.9, "NK": 1, "CD4T": -0.25, "B": -0.15, "Plasma": -0.1, "Monocyte": -0.2, "Macrophage": -0.2, "DC": -0.1}
    },
    {
      "name": "cytotoxic_program_cap",
      "bias": -4,
      "genes": {"CCL5": 1.2, "NKG7": 1, "GZMK": 0.65, "GZMA": 0.6, "GZMH": 0.8, "CTSW": 0.6, "PRF1": 0.7, "GZMB": 0.65, "FGFBP2": 0.7, "GNLY": 0.8, "CST7": 0.5, "HOPX": 0.4, "CCL4": 0.35},
      "out": {"CD8T": -0.9, "NK": -1, "CD4T": 0.25, "B": 0.15, "Plasma": 0.1, "Monocyte": 0.2, "Macrophage": 0.2, "DC": 0.1}
    },
    {
      "name": "NK_identity",
      "bias": 0,
      "genes": {"GNLY": 1.7, "KLRD1": 1.2, "KLRF1": 1.3, "NCR3": 1.2, "FCER1G": 0.75, "TYROBP": 0.5, "SH2D1B": 1.3, "S1PR5": 1.1, "KIR3DL1": 1.2, "KLRC1": 0.9, "KLRC2": 0.9, "XCL1": 0.6, "XCL2": 0.6},
      "out": {"NK": 1.6, "CD8T": 0.1, "CD4T": -0.2, "B": -0.2, "Plasma": -0.15, "Monocyte": -0.25, "Macrophage": -0.25, "DC": -0.15}
    },
    {
      "name": "NK_identity_cap",
      "bias": -4.5,
      "genes": {"GNLY": 1.7, "KLRD1": 1.2, "KLRF1": 1.3, "NCR3": 1.2, "FCER1G": 0.75, "TYROBP": 0.5, "SH2D1B": 1.3, "S1PR5": 1.1, "KIR3DL1": 1.2, "KLRC1": 0.9, "KLRC2": 0.9, "XCL1": 0.6, "XCL2": 0.6},
      "out": {"NK": -1.6, "CD8T": -0.1, "CD4T": 0.2, "B": 0.2, "Plasma": 0.15, "Monocyte": 0.25, "Macrophage": 0.25, "DC": 0.15}
    },
    {
      "name": "NK_support",
      "bias": 0,
      "genes": {"IL2RB": 0.8, "KLRK1": 0.7, "NKG7": 0.5, "PRF1": 0.5, "GZMM": 0.6, "FGFBP2": 0.8, "SPON2": 0.8, "MATK": 0.5, "ADGRG1": 0.7, "CD160": 0.6, "CLIC3": 0.6, "PYHIN1": 0.4, "CMC1": 0.4},
      "out": {"NK": 0.7, "CD8T": 0.2}
    },
    {
      "name": "NK_support_cap",
      "bias": -2.5,
      "genes": {"IL2RB": 0.8, "KLRK1": 0.7, "NKG7": 0.5, "PRF1": 0.5, "GZMM": 0.6, "FGFBP2": 0.8, "SPON2": 0.8, "MATK": 0.5, "ADGRG1": 0.7, "CD160": 0.6, "CLIC3": 0.6, "PYHIN1": 0.4, "CMC1": 0.4},
      "out": {"NK": -0.7, "CD8T": -0.2}
    },
    {
      "name": "regulatory_helper_T",
      "bias": -0.6,
      "genes": {"CTLA4": 1.2, "TNFRSF4": 0.9, "TNFRSF18": 0.8, "TIGIT": 0.35, "BATF": 0.3, "NKG7": -0.5, "CCL5": -0.7, "CD8B": -1.2},
      "out": {"CD4T": 1.1, "CD8T": 0.1}
    },
    {
      "name": "myeloid_identity",
      "bias": 0,
      "genes": {"LYZ": 1, "TYROBP": 0.9, "FCER1G": 0.7, "LST1": 0.8, "AIF1": 0.7, "CTSS": 0.5, "LILRB1": 0.5, "SPI1": 0.35, "CYBA": 0.2, "FCGR2A": 0.45, "LILRB2": 0.7, "CTSD": 0.25, "MS4A7": 0.5, "CST3": 0.6},
      "out": {"Monocyte": 1.25, "Macrophage": 1.25, "DC": 0.9, "B": -0.3, "Plasma": -0.3, "CD4T": -0.4, "CD8T": -0.4}
    },
    {
      "name": "myeloid_identity_cap",
      "bias": -4,
      "genes": {"LYZ": 1, "TYROBP": 0.9, "FCER1G": 0.7, "LST1": 0.8, "AIF1": 0.7, "CTSS": 0.5, "LILRB1": 0.5, "SPI1": 0.35, "CYBA": 0.2, "FCGR2A": 0.45, "LILRB2": 0.7, "CTSD": 0.25, "MS4A7": 0.5, "CST3": 0.6},
      "out": {"Monocyte": -1.25, "Macrophage": -1.25, "DC": -0.9, "B": 0.3, "Plasma": 0.3, "CD4T": 0.4, "CD8T": 0.4}
    },
    {
      "name": "classical_monocyte",
      "bias": 0,
      "genes": {"S100A8": 1.1, "S100A9": 1.1, "S100A12": 1.1, "FCN1": 1.4, "VCAN": 1.2, "CD14": 0.8, "RETN": 1.1},
      "out": {"Monocyte": 1.6, "Macrophage": 0.1, "DC": -0.3}
    },
    {
      "name": "classical_monocyte_cap",
      "bias": -4,
      "genes": {"S100A8": 1.1, "S100A9": 1.1, "S100A12": 1.1, "FCN1": 1.4, "VCAN": 1.2, "CD14": 0.8, "RETN": 1.1},
      "out": {"Monocyte": -1.6, "Macrophage": -0.1, "DC": 0.3}
    },
    {
      "name": "monocyte_receptors",
      "bias": 0,
      "genes": {"FPR1": 0.8, "TREM1": 1.1, "CSF3R": 0.8, "C5AR1": 0.9, "MNDA": 0.5, "LILRA5": 0.9, "LILRB2": 0.6, "CD300E": 1.2, "MCEMP1": 0.8, "PLBD1": 0.5, "NLRP3": 0.5, "CLEC7A": 0.3, "SLC11A1": 0.4, "CEBPD": 0.3, "CEBPB": 0.2},
      "out": {"Monocyte": 1, "Macrophage": 0.15, "DC": -0.1}
    },
    {
      "name": "monocyte_receptors_cap",
      "bias": -2.5,
      "genes": {"FPR1": 0.8, "TREM1": 1.1, "CSF3R": 0.8, "C5AR1": 0.9, "MNDA": 0.5, "LILRA5": 0.9, "LILRB2": 0.6, "CD300E": 1.2, "MCEMP1": 0.8, "PLBD1": 0.5, "NLRP3": 0.5, "CLEC7A": 0.3, "SLC11A1": 0.4, "CEBPD": 0.3, "CEBPB": 0.2},
      "out": {"Monocyte": -1, "Macrophage": -0.15, "DC": 0.1}
    },
    {
      "name": "nonclassical_monocyte",
      "bias": -1.5,
      "genes": {"FCGR3A": 0.9, "MS4A7": 0.9, "LST1": 0.5, "AIF1": 0.5, "LILRB1": 0.5, "IFITM3": 0.3, "CDKN1A": 0.25, "RHOC": 0.25, "SAT1": 0.2, "FGL2": 0.35, "LILRA5": 0.8, "C1QA": -1, "C1QB": -1, "C1QC": -1, "APOE": -0.7, "APOC1": -0.7, "GPNMB": -0.6, "MRC1": -0.8},
      "out": {"Monocyte": 1.2, "DC": -0.3}
    },
    {
      "name": "macrophage_complement",
      "bias": 0,
      "genes": {"C1QA": 1, "C1QB": 1, "C1QC": 1},
      "out": {"Macrophage": 2, "Monocyte": -0.35, "DC": -0.4}
    },
    {
      "name": "macrophage_complement_cap",
      "bias": -2.2,
      "genes": {"C1QA": 1, "C1QB": 1, "C1QC": 1},
      "out": {"Macrophage": -2, "Monocyte": 0.35, "DC": 0.4}
    },
    {
      "name": "macrophage_lipid",
      "bias": -0.5,
      "genes": {"APOE": 1.2, "APOC1": 1.3, "LPL": 1.1, "APOC2": 0.9, "GPNMB": 1, "SPP1": 0.9, "FABP4": 1.2, "LIPA": 0.15, "GLUL": 0.2, "LGMN": 0.2, "PLIN2": 0.2, "CYP27A1": 0.4, "CH25H": 0.3, "LGALS3": 0.15},
      "out": {"Macrophage": 1.3, "Monocyte": 0.05, "DC": -0.15}
    },
    {
      "name": "macrophage_lipid_cap",
      "bias": -3.5,
      "genes": {"APOE": 1.2, "APOC1": 1.3, "LPL": 1.1, "APOC2": 0.9, "GPNMB": 1, "SPP1": 0.9, "FABP4": 1.2, "LIPA": 0.15, "GLUL": 0.2, "LGMN": 0.2, "PLIN2": 0.2, "CYP27A1": 0.4, "CH25H": 0.3, "LGALS3": 0.15},
      "out": {"Macrophage": -1.3, "Monocyte": -0.05, "DC": 0.15}
    },
    {
      "name": "resident_macrophage",
      "bias": -0.3,
      "genes": {"CD163": 1.1, "MRC1": 1.2, "MSR1": 1.1, "MARCO": 1.4, "VSIG4": 1.4, "CD5L": 1.4, "STAB1": 1.2, "SELENOP": 0.6, "RNASE1": 0.6, "SLC40A1": 0.9, "FBP1": 0.6, "DAB2": 0.6, "MAFB": 0.4, "CCL18": 0.9},
      "out": {"Macrophage": 1.5, "Monocyte": 0.1, "DC": -0.25}
    },
    {
      "name": "resident_macrophage_cap",
      "bias": -3.8,
      "genes": {"CD163": 1.1, "MRC1": 1.2, "MSR1": 1.1, "MARCO": 1.4, "VSIG4": 1.4, "CD5L": 1.4, "STAB1": 1.2, "SELENOP": 0.6, "RNASE1": 0.6, "SLC40A1": 0.9, "FBP1": 0.6, "DAB2": 0.6, "MAFB": 0.4, "CCL18": 0.9},
      "out": {"Macrophage": -1.5, "Monocyte": -0.1, "DC": 0.25}
    },
    {
      "name": "remodeling_macrophage",
      "bias": -1.5,
      "genes": {"FABP4": 1.5, "NUPR1": 1, "SPP1": 1, "GPNMB": 1.2, "INHBA": 1, "CTSL": 0.2, "ACP5": 0.5, "CTSB": 0.15, "CTSD": 0.15, "PSAP": 0.1, "LGALS3": 0.15, "SAT1": 0.1},
      "out": {"Macrophage": 1.1}
    },
    {
      "name": "antigen_presentation",
      "bias": 0,
      "genes": {"HLA-DRA": 0.7, "HLA-DRB1": 0.6, "HLA-DRB5": 0.4, "HLA-DPA1": 0.55, "HLA-DPB1": 0.55, "HLA-DQA1": 0.65, "HLA-DQA2": 0.5, "HLA-DQB1": 0.65, "CD74": 0.7, "HLA-DMA": 0.2, "HLA-DMB": 0.2, "CIITA": 0.3},
      "out": {"DC": 1.05, "B": 0.35, "Macrophage": 0.15, "Monocyte": 0.1}
    },
    {
      "name": "antigen_presentation_cap",
      "bias": -4.4,
      "genes": {"HLA-DRA": 0.7, "HLA-DRB1": 0.6, "HLA-DRB5": 0.4, "HLA-DPA1": 0.55, "HLA-DPB1": 0.55, "HLA-DQA1": 0.65, "HLA-DQA2": 0.5, "HLA-DQB1": 0.65, "CD74": 0.7, "HLA-DMA": 0.2, "HLA-DMB": 0.2, "CIITA": 0.3},
      "out": {"DC": -1.05, "B": -0.35, "Macrophage": -0.15, "Monocyte": -0.1}
    },
    {
      "name": "conventional_DC",
      "bias": 0,
      "genes": {"CD1C": 1.8, "CLEC10A": 1.8, "DNASE1L3": 1.7},
      "out": {"DC": 2, "B": 0.1}
    },
    {
      "name": "conventional_DC_cap",
      "bias": -3.2,
      "genes": {"CD1C": 1.8, "CLEC10A": 1.8, "DNASE1L3": 1.7},
      "out": {"DC": -2, "B": -0.1}
    },
    {
      "name": "DC_support",
      "bias": -1.7,
      "genes": {"CST3": 0.65, "IRF8": 0.75, "CPVL": 0.6, "FCER1G": 0.3, "ITGAX": 0.5, "ALOX5AP": 0.35, "NAAA": 0.3, "RNASET2": 0.2, "COTL1": 0.2, "TMEM176A": 0.6, "TMEM176B": 0.6, "LY86": 0.3, "CD83": 0.3, "RELB": 0.3, "LSP1": 0.2, "S100A8": -0.7, "S100A9": -0.7, "FCN1": -0.6, "C1QA": -0.6, "C1QB": -0.6, "C1QC": -0.6, "APOC1": -0.5, "MRC1": -0.4},
      "out": {"DC": 0.85}
    },
    {
      "name": "migratory_DC",
      "bias": -0.7,
      "genes": {"LAMP3": 1.5, "FSCN1": 1.2, "IDO1": 1.1, "CCL17": 1.2, "CD83": 0.55, "CCR7": 0.5, "RELB": 0.5, "MARCKSL1": 0.35, "CCL20": 0.3},
      "out": {"DC": 1.8}
    },
    {
      "name": "migratory_DC_cap",
      "bias": -4.2,
      "genes": {"LAMP3": 1.5, "FSCN1": 1.2, "IDO1": 1.1, "CCL17": 1.2, "CD83": 0.55, "CCR7": 0.5, "RELB": 0.5, "MARCKSL1": 0.35, "CCL20": 0.3},
      "out": {"DC": -1.8}
    },
    {
      "name": "plasmacytoid_DC",
      "bias": -1.3,
      "genes": {"TCF4": 1.3, "IL3RA": 1.3, "GZMB": 0.7, "ITM2C": 0.8, "SPIB": 0.7, "BCL11A": 0.6, "IRF7": 0.6, "IRF8": 0.4, "BST2": 0.5, "JCHAIN": 0.5, "MZB1": 0.35, "NKG7": -1, "GNLY": -1.4, "KLRD1": -0.7, "CCL5": -0.5, "CD3D": -0.8, "CD3E": -0.8, "CD79B": -0.8, "MS4A1": -1, "DERL3": -0.8, "SDC1": -0.8, "TNFRSF17": -1},
      "out": {"DC": 1.6, "Plasma": -0.2, "NK": -0.3, "B": -0.2}
    },
    {
      "name": "plasmacytoid_DC_cap",
      "bias": -5.8,
      "genes": {"TCF4": 1.3, "IL3RA": 1.3, "GZMB": 0.7, "ITM2C": 0.8, "SPIB": 0.7, "BCL11A": 0.6, "IRF7": 0.6, "IRF8": 0.4, "BST2": 0.5, "JCHAIN": 0.5, "MZB1": 0.35, "NKG7": -1, "GNLY": -1.4, "KLRD1": -0.7, "CCL5": -0.5, "CD3D": -0.8, "CD3E": -0.8, "CD79B": -0.8, "MS4A1": -1, "DERL3": -0.8, "SDC1": -0.8, "TNFRSF17": -1},
      "out": {"DC": -1.6, "Plasma": 0.2, "NK": 0.3, "B": 0.2}
    },
    {
      "name": "noncytotoxic_granzyme_DC",
      "bias": -1.9,
      "genes": {"GZMB": 2, "TCF4": 0.8, "IRF7": 0.6, "ITM2C": 0.6, "IL3RA": 0.8, "SPIB": 0.4, "NKG7": -2, "GNLY": -2, "PRF1": -1, "CCL5": -1, "CD3D": -1, "CD3E": -1, "MS4A1": -1, "SDC1": -0.7, "DERL3": -0.7},
      "out": {"DC": 1.5}
    },
    {
      "name": "DC_marker_MHC_conjunction",
      "bias": -2,
      "genes": {"CD1C": 2, "CLEC10A": 2, "DNASE1L3": 2, "HLA-DQA1": 0.5, "HLA-DQB1": 0.5, "HLA-DPA1": 0.3, "HLA-DPB1": 0.3, "CD74": 0.4, "MS4A1": -1, "CD79B": -1, "C1QA": -0.6, "C1QC": -0.6},
      "out": {"DC": 1.7, "Monocyte": -0.2}
    }
  ],
  "type_bias": {
    "B": -0.4,
    "Plasma": -1.1,
    "CD4T": 0.4,
    "CD8T": -0.9,
    "NK": -0.8,
    "Monocyte": -0.3,
    "Macrophage": -0.5,
    "DC": -0.6
  }
}
```