I relied on established lineage, cytotoxic, antigen-presentation, and secretory programs. Paired ReLUs cap marker evidence, while co-expression gates and competing-lineage penalties reduce shared-marker effects. These weights are hand-set, untrained, and unvalidated.

```json
{
  "units": [
    {
      "name": "T_lineage",
      "bias": 0,
      "genes": {"CD3D": 1.2, "CD3E": 1.2, "CD3G": 0.8, "TRAC": 1.1, "TRBC1": 0.9, "TRBC2": 0.9, "BCL11B": 0.8},
      "out": {"B": -0.45, "Plasma": -0.35, "CD4T": 2.1, "CD8T": 2.1, "NK": -1.2, "Monocyte": -0.45, "Macrophage": -0.45, "DC": -0.45}
    },
    {
      "name": "T_lineage_cap",
      "bias": -4,
      "genes": {"CD3D": 1.2, "CD3E": 1.2, "CD3G": 0.8, "TRAC": 1.1, "TRBC1": 0.9, "TRBC2": 0.9, "BCL11B": 0.8},
      "out": {"B": 0.45, "Plasma": 0.35, "CD4T": -2.1, "CD8T": -2.1, "NK": 1.2, "Monocyte": 0.45, "Macrophage": 0.45, "DC": 0.45}
    },
    {
      "name": "T_support",
      "bias": -0.6,
      "genes": {"IL32": 0.6, "CD2": 0.6, "CD7": 0.4, "LCK": 0.5, "LAT": 0.4, "PTPRCAP": 0.4, "TRAT1": 0.8, "CD6": 0.7, "SKAP1": 0.6, "GIMAP7": 0.35, "GIMAP4": 0.3, "GIMAP5": 0.3, "LIME1": 0.3},
      "out": {"B": -0.15, "Plasma": -0.15, "CD4T": 0.8, "CD8T": 0.8, "NK": 0.25, "Monocyte": -0.2, "Macrophage": -0.2, "DC": -0.15}
    },
    {
      "name": "T_support_cap",
      "bias": -3.1,
      "genes": {"IL32": 0.6, "CD2": 0.6, "CD7": 0.4, "LCK": 0.5, "LAT": 0.4, "PTPRCAP": 0.4, "TRAT1": 0.8, "CD6": 0.7, "SKAP1": 0.6, "GIMAP7": 0.35, "GIMAP4": 0.3, "GIMAP5": 0.3, "LIME1": 0.3},
      "out": {"B": 0.15, "Plasma": 0.15, "CD4T": -0.8, "CD8T": -0.8, "NK": -0.25, "Monocyte": 0.2, "Macrophage": 0.2, "DC": 0.15}
    },
    {
      "name": "CD8A",
      "bias": 0,
      "genes": {"CD8A": 1},
      "out": {"CD4T": -0.5, "CD8T": 3.2, "NK": 0.5}
    },
    {
      "name": "CD8B",
      "bias": 0,
      "genes": {"CD8B": 1},
      "out": {"CD4T": -1.5, "CD8T": 5.5, "NK": -0.8}
    },
    {
      "name": "CD8A_with_T_receptor",
      "bias": -2.5,
      "genes": {"CD8A": 2.5, "CD3D": 0.5, "CD3E": 0.5, "TRAC": 0.5, "TRBC1": 0.4, "TRBC2": 0.4, "CD3G": 0.2},
      "out": {"CD4T": -0.2, "CD8T": 0.8, "NK": -0.25}
    },
    {
      "name": "Cytotoxic_program",
      "bias": -0.5,
      "genes": {"NKG7": 1.2, "CCL5": 1, "GZMA": 0.6, "GZMB": 0.9, "GZMH": 0.9, "GZMK": 0.65, "GZMM": 0.45, "PRF1": 0.8, "CST7": 0.7, "CTSW": 0.6},
      "out": {"B": -0.15, "Plasma": -0.15, "CD4T": -0.25, "CD8T": 0.95, "NK": 1, "Monocyte": -0.1, "Macrophage": -0.1, "DC": -0.05}
    },
    {
      "name": "Cytotoxic_program_cap",
      "bias": -4.5,
      "genes": {"NKG7": 1.2, "CCL5": 1, "GZMA": 0.6, "GZMB": 0.9, "GZMH": 0.9, "GZMK": 0.65, "GZMM": 0.45, "PRF1": 0.8, "CST7": 0.7, "CTSW": 0.6},
      "out": {"B": 0.15, "Plasma": 0.15, "CD4T": 0.25, "CD8T": -0.95, "NK": -1, "Monocyte": 0.1, "Macrophage": 0.1, "DC": 0.05}
    },
    {
      "name": "Helper_naive_memory",
      "bias": 0,
      "genes": {"IL7R": 1.6, "CCR7": 0.5, "TCF7": 0.4, "LEF1": 0.4, "LTB": 0.5, "GATA3": 0.9, "AQP3": 0.7, "IL4R": 0.5},
      "out": {"CD4T": 0.8, "CD8T": 0.15, "NK": -0.25}
    },
    {
      "name": "Helper_naive_memory_cap",
      "bias": -3,
      "genes": {"IL7R": 1.6, "CCR7": 0.5, "TCF7": 0.4, "LEF1": 0.4, "LTB": 0.5, "GATA3": 0.9, "AQP3": 0.7, "IL4R": 0.5},
      "out": {"CD4T": -0.8, "CD8T": -0.15, "NK": 0.25}
    },
    {
      "name": "Regulatory_helper_context",
      "bias": -1,
      "genes": {"CTLA4": 1.1, "TNFRSF4": 0.7, "TNFRSF18": 0.7, "TIGIT": 0.4, "GATA3": 0.7, "IL7R": 0.3, "CD8A": -0.8, "CD8B": -1.2, "GNLY": -0.7, "FGFBP2": -0.7},
      "out": {"CD4T": 1.3}
    },
    {
      "name": "NK_identity",
      "bias": -0.3,
      "genes": {"GNLY": 2, "KLRD1": 1.4, "KLRF1": 1.1, "KLRC1": 0.8, "KLRC2": 0.8, "KIR3DL1": 0.8, "NCR3": 0.6, "S1PR5": 0.7, "SH2D1B": 0.7, "FGFBP2": 0.6, "XCL1": 0.7, "XCL2": 0.7, "CD160": 0.4, "SPON2": 0.6, "IL2RB": 0.4},
      "out": {"B": -0.2, "Plasma": -0.2, "CD4T": -0.35, "CD8T": 0.15, "NK": 2, "Monocyte": -0.2, "Macrophage": -0.2, "DC": -0.2}
    },
    {
      "name": "NK_identity_cap",
      "bias": -4.3,
      "genes": {"GNLY": 2, "KLRD1": 1.4, "KLRF1": 1.1, "KLRC1": 0.8, "KLRC2": 0.8, "KIR3DL1": 0.8, "NCR3": 0.6, "S1PR5": 0.7, "SH2D1B": 0.7, "FGFBP2": 0.6, "XCL1": 0.7, "XCL2": 0.7, "CD160": 0.4, "SPON2": 0.6, "IL2RB": 0.4},
      "out": {"B": 0.2, "Plasma": 0.2, "CD4T": 0.35, "CD8T": -0.15, "NK": -2, "Monocyte": 0.2, "Macrophage": 0.2, "DC": 0.2}
    },
    {
      "name": "NK_innate_adaptor_context",
      "bias": -2,
      "genes": {"NKG7": 1, "GNLY": 1, "KLRD1": 0.7, "TYROBP": 1, "FCER1G": 1, "CD3D": -1.5, "CD3E": -1.5, "TRAC": -1.5, "TRBC1": -0.8, "TRBC2": -0.8},
      "out": {"NK": 1.3, "CD8T": -0.1, "Monocyte": -0.25, "Macrophage": -0.25, "DC": -0.2}
    },
    {
      "name": "B_identity",
      "bias": 0,
      "genes": {"MS4A1": 2, "CD79A": 1.4, "CD79B": 1.2, "BANK1": 1.2, "CD19": 1.6, "CD22": 1.2, "CD72": 0.9, "FCRLA": 0.8, "BLNK": 0.7, "TNFRSF13C": 1.2, "TCL1A": 0.8, "VPREB3": 0.8, "FCMR": 0.8, "POU2AF1": 0.5},
      "out": {"B": 2.1, "Plasma": 0.2, "CD4T": -0.4, "CD8T": -0.4, "NK": -0.4, "Monocyte": -0.4, "Macrophage": -0.4, "DC": -0.4}
    },
    {
      "name": "B_identity_cap",
      "bias": -4.5,
      "genes": {"MS4A1": 2, "CD79A": 1.4, "CD79B": 1.2, "BANK1": 1.2, "CD19": 1.6, "CD22": 1.2, "CD72": 0.9, "FCRLA": 0.8, "BLNK": 0.7, "TNFRSF13C": 1.2, "TCL1A": 0.8, "VPREB3": 0.8, "FCMR": 0.8, "POU2AF1": 0.5},
      "out": {"B": -2.1, "Plasma": -0.2, "CD4T": 0.4, "CD8T": 0.4, "NK": 0.4, "Monocyte": 0.4, "Macrophage": 0.4, "DC": 0.4}
    },
    {
      "name": "Immunoglobulin_support",
      "bias": 0,
      "genes": {"IGKC": 1, "IGLC1": 0.8, "IGLC2": 0.8, "IGLC3": 0.8, "IGHM": 1, "IGHD": 0.8, "IGHA1": 0.8, "IGHA2": 0.8, "IGHG1": 0.8, "IGHG2": 0.8, "IGHG3": 0.8, "IGHG4": 0.8},
      "out": {"B": 0.9, "Plasma": 0.9}
    },
    {
      "name": "Immunoglobulin_support_cap",
      "bias": -2.5,
      "genes": {"IGKC": 1, "IGLC1": 0.8, "IGLC2": 0.8, "IGLC3": 0.8, "IGHM": 1, "IGHD": 0.8, "IGHA1": 0.8, "IGHA2": 0.8, "IGHG1": 0.8, "IGHG2": 0.8, "IGHG3": 0.8, "IGHG4": 0.8},
      "out": {"B": -0.9, "Plasma": -0.9}
    },
    {
      "name": "B_antigen_presentation_context",
      "bias": -1.6,
      "genes": {"CD74": 0.8, "HLA-DRA": 0.6, "HLA-DRB1": 0.5, "IGHM": 0.8, "IGHD": 0.6, "IGKC": 0.6, "IGLC1": 0.6, "IGLC2": 0.6, "IGLC3": 0.6, "LYZ": -1, "TYROBP": -1, "FCER1G": -0.8, "MZB1": -1, "JCHAIN": -0.5},
      "out": {"B": 1.2}
    },
    {
      "name": "Plasma_identity",
      "bias": -0.4,
      "genes": {"MZB1": 1.6, "DERL3": 2, "TNFRSF17": 2, "SDC1": 1.6, "JCHAIN": 1, "TENT5C": 1.1, "ELL2": 0.9, "PRDM1": 0.7, "SLAMF7": 0.5},
      "out": {"B": -0.5, "Plasma": 2.25, "DC": -0.15}
    },
    {
      "name": "Plasma_identity_cap",
      "bias": -4.4,
      "genes": {"MZB1": 1.6, "DERL3": 2, "TNFRSF17": 2, "SDC1": 1.6, "JCHAIN": 1, "TENT5C": 1.1, "ELL2": 0.9, "PRDM1": 0.7, "SLAMF7": 0.5},
      "out": {"B": 0.5, "Plasma": -2.25, "DC": 0.15}
    },
    {
      "name": "Secretory_apparatus",
      "bias": -1.8,
      "genes": {"XBP1": 1.1, "FKBP11": 1.1, "SEC11C": 0.7, "SSR4": 0.5, "TXNDC5": 0.7, "PDIA4": 0.5, "PRDX4": 0.5, "HSP90B1": 0.5, "HSPA5": 0.4, "PDIA6": 0.4, "CALR": 0.4, "SEC61B": 0.3, "SSR3": 0.3, "SPCS2": 0.3, "P4HB": 0.3, "ERLEC1": 0.3},
      "out": {"Plasma": 1.6}
    },
    {
      "name": "Secretory_apparatus_cap",
      "bias": -4.8,
      "genes": {"XBP1": 1.1, "FKBP11": 1.1, "SEC11C": 0.7, "SSR4": 0.5, "TXNDC5": 0.7, "PDIA4": 0.5, "PRDX4": 0.5, "HSP90B1": 0.5, "HSPA5": 0.4, "PDIA6": 0.4, "CALR": 0.4, "SEC61B": 0.3, "SSR3": 0.3, "SPCS2": 0.3, "P4HB": 0.3, "ERLEC1": 0.3},
      "out": {"Plasma": -1.6}
    },
    {
      "name": "Antibody_secretory_coexpression",
      "bias": -2.5,
      "genes": {"IGKC": 0.6, "IGLC1": 0.6, "IGLC2": 0.6, "IGLC3": 0.6, "IGHA1": 0.6, "IGHA2": 0.6, "IGHG1": 0.6, "IGHG2": 0.6, "IGHG3": 0.6, "IGHG4": 0.6, "IGHM": 0.4, "MZB1": 0.8, "DERL3": 0.8, "JCHAIN": 0.6, "XBP1": 0.8, "FKBP11": 0.7, "SEC11C": 0.5, "SSR4": 0.3, "TXNDC5": 0.4},
      "out": {"Plasma": 1.4}
    },
    {
      "name": "Myeloid_lineage",
      "bias": -0.8,
      "genes": {"LYZ": 1.1, "CST3": 0.8, "TYROBP": 0.8, "FCER1G": 0.8, "LST1": 0.8, "AIF1": 0.6, "CTSS": 0.5, "SPI1": 0.5, "CYBB": 0.4, "FCGR2A": 0.5, "LILRB1": 0.4, "LILRB2": 0.5, "MPEG1": 0.5, "COTL1": 0.25, "CTSD": 0.3, "PSAP": 0.2, "CYBA": 0.15},
      "out": {"B": -0.4, "Plasma": -0.3, "CD4T": -0.4, "CD8T": -0.4, "NK": 0.1, "Monocyte": 1.25, "Macrophage": 1.25, "DC": 1.05}
    },
    {
      "name": "Myeloid_lineage_cap",
      "bias": -4.8,
      "genes": {"LYZ": 1.1, "CST3": 0.8, "TYROBP": 0.8, "FCER1G": 0.8, "LST1": 0.8, "AIF1": 0.6, "CTSS": 0.5, "SPI1": 0.5, "CYBB": 0.4, "FCGR2A": 0.5, "LILRB1": 0.4, "LILRB2": 0.5, "MPEG1": 0.5, "COTL1": 0.25, "CTSD": 0.3, "PSAP": 0.2, "CYBA": 0.15},
      "out": {"B": 0.4, "Plasma": 0.3, "CD4T": 0.4, "CD8T": 0.4, "NK": -0.1, "Monocyte": -1.25, "Macrophage": -1.25, "DC": -1.05}
    },
    {
      "name": "Classical_monocyte",
      "bias": -0.4,
      "genes": {"S100A8": 1.2, "S100A9": 1.2, "S100A12": 1.3, "FCN1": 1.6, "VCAN": 1.5, "MNDA": 0.6, "CD14": 0.7, "SERPINA1": 0.5, "FPR1": 0.7, "CSF3R": 0.6, "RETN": 1, "CFP": 0.5, "PLBD1": 0.6, "TREM1": 0.8, "MCEMP1": 0.7, "IL1R2": 0.6, "LILRB2": 0.4, "CSTA": 0.3, "LYZ": 0.2, "CTSS": 0.2},
      "out": {"Monocyte": 1.9, "Macrophage": -0.35, "DC": -0.45}
    },
    {
      "name": "Classical_monocyte_cap",
      "bias": -4.4,
      "genes": {"S100A8": 1.2, "S100A9": 1.2, "S100A12": 1.3, "FCN1": 1.6, "VCAN": 1.5, "MNDA": 0.6, "CD14": 0.7, "SERPINA1": 0.5, "FPR1": 0.7, "CSF3R": 0.6, "RETN": 1, "CFP": 0.5, "PLBD1": 0.6, "TREM1": 0.8, "MCEMP1": 0.7, "IL1R2": 0.6, "LILRB2": 0.4, "CSTA": 0.3, "LYZ": 0.2, "CTSS": 0.2},
      "out": {"Monocyte": -1.9, "Macrophage": 0.35, "DC": 0.45}
    },
    {
      "name": "Nonclassical_monocyte_context",
      "bias": -1.5,
      "genes": {"FCGR3A": 1.4, "LST1": 0.8, "MS4A7": 0.8, "IFITM3": 0.5, "LILRB1": 0.5, "LILRB2": 0.5, "AIF1": 0.4, "LYZ": 0.3, "SERPINA1": 0.5, "FCER1G": 0.4, "TYROBP": 0.4, "C1QA": -0.8, "C1QB": -0.8, "C1QC": -0.8, "APOE": -0.7, "MRC1": -0.7, "CD163": -0.5, "GNLY": -1, "NKG7": -0.4, "KLRD1": -0.6},
      "out": {"Monocyte": 1.7, "Macrophage": 0.25, "DC": -0.1}
    },
    {
      "name": "Nonclassical_monocyte_context_cap",
      "bias": -4.5,
      "genes": {"FCGR3A": 1.4, "LST1": 0.8, "MS4A7": 0.8, "IFITM3": 0.5, "LILRB1": 0.5, "LILRB2": 0.5, "AIF1": 0.4, "LYZ": 0.3, "SERPINA1": 0.5, "FCER1G": 0.4, "TYROBP": 0.4, "C1QA": -0.8, "C1QB": -0.8, "C1QC": -0.8, "APOE": -0.7, "MRC1": -0.7, "CD163": -0.5, "GNLY": -1, "NKG7": -0.4, "KLRD1": -0.6},
      "out": {"Monocyte": -1.7, "Macrophage": -0.25, "DC": 0.1}
    },
    {
      "name": "Inflammatory_myeloid",
      "bias": -1.3,
      "genes": {"IL1B": 0.9, "CXCL8": 0.7, "CXCL2": 0.5, "CXCL3": 0.5, "NLRP3": 0.7, "C15orf48": 0.6, "PLAUR": 0.5, "NFKBIZ": 0.4, "EREG": 0.5, "S100A8": 0.4, "S100A9": 0.4},
      "out": {"Monocyte": 0.55, "Macrophage": 0.35, "DC": 0.1}
    },
    {
      "name": "Inflammatory_myeloid_cap",
      "bias": -3.8,
      "genes": {"IL1B": 0.9, "CXCL8": 0.7, "CXCL2": 0.5, "CXCL3": 0.5, "NLRP3": 0.7, "C15orf48": 0.6, "PLAUR": 0.5, "NFKBIZ": 0.4, "EREG": 0.5, "S100A8": 0.4, "S100A9": 0.4},
      "out": {"Monocyte": -0.55, "Macrophage": -0.35, "DC": -0.1}
    },
    {
      "name": "Resident_macrophage",
      "bias": -0.5,
      "genes": {"C1QA": 1.3, "C1QB": 1.3, "C1QC": 1.3, "APOC1": 1, "APOE": 0.9, "CD163": 1.2, "MRC1": 1.5, "MSR1": 1.3, "MARCO": 1.7, "VSIG4": 1.7, "CD5L": 1.7, "STAB1": 1.2, "SELENOP": 0.7, "CCL18": 0.9, "RNASE1": 0.7, "LGMN": 0.6},
      "out": {"Monocyte": -0.35, "Macrophage": 2, "DC": -0.35}
    },
    {
      "name": "Resident_macrophage_cap",
      "bias": -5,
      "genes": {"C1QA": 1.3, "C1QB": 1.3, "C1QC": 1.3, "APOC1": 1, "APOE": 0.9, "CD163": 1.2, "MRC1": 1.5, "MSR1": 1.3, "MARCO": 1.7, "VSIG4": 1.7, "CD5L": 1.7, "STAB1": 1.2, "SELENOP": 0.7, "CCL18": 0.9, "RNASE1": 0.7, "LGMN": 0.6},
      "out": {"Monocyte": 0.35, "Macrophage": -2, "DC": 0.35}
    },
    {
      "name": "Macrophage_lipid_lysosome",
      "bias": -1,
      "genes": {"SPP1": 1.4, "GPNMB": 1.4, "FABP4": 1.5, "LPL": 1.2, "APOC2": 0.8, "NUPR1": 0.7, "SLC40A1": 0.8, "HMOX1": 0.8, "CD36": 0.6, "CTSL": 0.4, "ACP5": 0.6, "LIPA": 0.4, "LGALS3": 0.3, "CTSD": 0.3, "CTSB": 0.2, "MAFB": 0.5, "FABP5": 0.4},
      "out": {"Monocyte": 0.1, "Macrophage": 1.5, "DC": -0.1}
    },
    {
      "name": "Macrophage_lipid_lysosome_cap",
      "bias": -5,
      "genes": {"SPP1": 1.4, "GPNMB": 1.4, "FABP4": 1.5, "LPL": 1.2, "APOC2": 0.8, "NUPR1": 0.7, "SLC40A1": 0.8, "HMOX1": 0.8, "CD36": 0.6, "CTSL": 0.4, "ACP5": 0.6, "LIPA": 0.4, "LGALS3": 0.3, "CTSD": 0.3, "CTSB": 0.2, "MAFB": 0.5, "FABP5": 0.4},
      "out": {"Monocyte": -0.1, "Macrophage": -1.5, "DC": 0.1}
    },
    {
      "name": "MHC_II_program",
      "bias": -1.8,
      "genes": {"HLA-DRA": 1, "HLA-DRB1": 0.8, "HLA-DPA1": 0.8, "HLA-DPB1": 0.8, "HLA-DQA1": 0.5, "HLA-DQA2": 0.5, "HLA-DQB1": 0.5, "HLA-DRB5": 0.4, "CD74": 1, "HLA-DMA": 0.4, "HLA-DMB": 0.4, "CIITA": 0.6},
      "out": {"B": 0.6, "Plasma": -0.1, "CD4T": -0.1, "CD8T": -0.1, "NK": -0.15, "Monocyte": 0.1, "Macrophage": 0.2, "DC": 1.4}
    },
    {
      "name": "MHC_II_program_cap",
      "bias": -5.3,
      "genes": {"HLA-DRA": 1, "HLA-DRB1": 0.8, "HLA-DPA1": 0.8, "HLA-DPB1": 0.8, "HLA-DQA1": 0.5, "HLA-DQA2": 0.5, "HLA-DQB1": 0.5, "HLA-DRB5": 0.4, "CD74": 1, "HLA-DMA": 0.4, "HLA-DMB": 0.4, "CIITA": 0.6},
      "out": {"B": -0.6, "Plasma": 0.1, "CD4T": 0.1, "CD8T": 0.1, "NK": 0.15, "Monocyte": -0.1, "Macrophage": -0.2, "DC": -1.4}
    },
    {
      "name": "Conventional_DC_identity",
      "bias": -0.25,
      "genes": {"CD1C": 2.6, "CLEC10A": 2.2, "DNASE1L3": 2, "THBD": 0.8},
      "out": {"DC": 2}
    },
    {
      "name": "Conventional_DC_identity_cap",
      "bias": -4.25,
      "genes": {"CD1C": 2.6, "CLEC10A": 2.2, "DNASE1L3": 2, "THBD": 0.8},
      "out": {"DC": -2}
    },
    {
      "name": "DC_accessory_context",
      "bias": -1.6,
      "genes": {"CPVL": 0.8, "IRF8": 0.7, "PLD4": 0.8, "PLD3": 0.6, "CST3": 0.3, "TMEM176A": 0.6, "TMEM176B": 0.6, "GPR183": 0.4, "CLEC7A": 0.6, "ITGAX": 0.5, "CD302": 0.4, "CLU": 0.5, "LGALS2": 0.7, "C1orf162": 0.4, "ID2": 0.2, "AHR": 0.3, "C1QA": -0.5, "C1QB": -0.5, "C1QC": -0.5, "S100A8": -0.5, "S100A9": -0.5, "FCN1": -0.7, "MS4A1": -0.6, "CD79A": -0.6, "NKG7": -0.4},
      "out": {"DC": 1.2}
    },
    {
      "name": "DC_accessory_context_cap",
      "bias": -4.1,
      "genes": {"CPVL": 0.8, "IRF8": 0.7, "PLD4": 0.8, "PLD3": 0.6, "CST3": 0.3, "TMEM176A": 0.6, "TMEM176B": 0.6, "GPR183": 0.4, "CLEC7A": 0.6, "ITGAX": 0.5, "CD302": 0.4, "CLU": 0.5, "LGALS2": 0.7, "C1orf162": 0.4, "ID2": 0.2, "AHR": 0.3, "C1QA": -0.5, "C1QB": -0.5, "C1QC": -0.5, "S100A8": -0.5, "S100A9": -0.5, "FCN1": -0.7, "MS4A1": -0.6, "CD79A": -0.6, "NKG7": -0.4},
      "out": {"DC": -1.2}
    },
    {
      "name": "Plasmacytoid_DC_context",
      "bias": -1.5,
      "genes": {"GZMB": 1.5, "TCF4": 1.5, "IL3RA": 1.5, "PLD4": 0.9, "IRF7": 0.5, "JCHAIN": 0.6, "ITM2C": 0.8, "SPIB": 0.5, "BCL11A": 0.4, "IRF8": 0.4, "NKG7": -1, "GNLY": -1, "PRF1": -0.7, "CCL5": -0.5, "CD3D": -0.8, "CD3E": -0.8, "TRAC": -0.6, "MS4A1": -0.8, "CD79B": -0.6, "DERL3": -0.8, "SDC1": -0.8, "TNFRSF17": -0.8, "XBP1": -0.3},
      "out": {"B": -0.2, "Plasma": -0.6, "NK": -0.1, "DC": 2.1}
    },
    {
      "name": "Plasmacytoid_DC_context_cap",
      "bias": -5.5,
      "genes": {"GZMB": 1.5, "TCF4": 1.5, "IL3RA": 1.5, "PLD4": 0.9, "IRF7": 0.5, "JCHAIN": 0.6, "ITM2C": 0.8, "SPIB": 0.5, "BCL11A": 0.4, "IRF8": 0.4, "NKG7": -1, "GNLY": -1, "PRF1": -0.7, "CCL5": -0.5, "CD3D": -0.8, "CD3E": -0.8, "TRAC": -0.6, "MS4A1": -0.8, "CD79B": -0.6, "DERL3": -0.8, "SDC1": -0.8, "TNFRSF17": -0.8, "XBP1": -0.3},
      "out": {"B": 0.2, "Plasma": 0.6, "NK": 0.1, "DC": -2.1}
    },
    {
      "name": "Migratory_mature_DC",
      "bias": -1,
      "genes": {"LAMP3": 2.5, "FSCN1": 1.6, "IDO1": 1.3, "CCL17": 1.4, "CCR7": 0.6, "CD83": 0.5, "RELB": 0.5, "BIRC3": 0.3, "CD3D": -0.5, "CD3E": -0.5, "TRAC": -0.5, "MS4A1": -0.5, "CD79A": -0.5, "C1QA": -0.5, "C1QB": -0.5, "C1QC": -0.5, "MRC1": -0.4},
      "out": {"DC": 1.8}
    },
    {
      "name": "Migratory_mature_DC_cap",
      "bias": -4.5,
      "genes": {"LAMP3": 2.5, "FSCN1": 1.6, "IDO1": 1.3, "CCL17": 1.4, "CCR7": 0.6, "CD83": 0.5, "RELB": 0.5, "BIRC3": 0.3, "CD3D": -0.5, "CD3E": -0.5, "TRAC": -0.5, "MS4A1": -0.5, "CD79A": -0.5, "C1QA": -0.5, "C1QB": -0.5, "C1QC": -0.5, "MRC1": -0.4},
      "out": {"DC": -1.8}
    }
  ],
  "type_bias": {
    "B": -0.5,
    "Plasma": -1.2,
    "CD4T": 0,
    "CD8T": -0.6,
    "NK": -0.5,
    "Monocyte": -0.3,
    "Macrophage": -0.5,
    "DC": -0.8
  }
}
```