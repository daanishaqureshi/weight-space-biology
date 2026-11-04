I relied on established lineage markers, antibody-secretory programs, cytotoxic/T-cell distinctions, and myeloid differentiation patterns. Thresholded combinations and capped scores limit shared-marker dominance. These weights are hand-set, not trained or validated.

```json
{
  "units": [
    {
      "name": "B_identity",
      "bias": 0,
      "genes": {
        "CD79A": 2.8, "CD79B": 2.4, "MS4A1": 3.4, "CD19": 2.4,
        "CD22": 1.8, "CD72": 1.5, "BANK1": 1.4, "BLK": 1.3,
        "FCMR": 1.5, "TNFRSF13C": 1.8, "CD37": 0.8,
        "CD74": 0.3, "POU2AF1": 0.6, "BLNK": 1.2
      },
      "out": {"B": 1, "Plasma": 0.1, "DC": -0.12}
    },
    {
      "name": "B_identity_cap",
      "bias": -12,
      "genes": {
        "CD79A": 2.8, "CD79B": 2.4, "MS4A1": 3.4, "CD19": 2.4,
        "CD22": 1.8, "CD72": 1.5, "BANK1": 1.4, "BLK": 1.3,
        "FCMR": 1.5, "TNFRSF13C": 1.8, "CD37": 0.8,
        "CD74": 0.3, "POU2AF1": 0.6, "BLNK": 1.2
      },
      "out": {"B": -1, "Plasma": -0.1, "DC": 0.12}
    },
    {
      "name": "B_accessory",
      "bias": 0,
      "genes": {
        "TCL1A": 1.8, "VPREB3": 1.5, "FCER2": 1.5,
        "LINC00926": 1.2, "FCRLA": 1.5, "FCRL5": 1.4,
        "CR2": 1.5, "CXCR5": 1, "NIBAN3": 0.8,
        "AFF3": 0.5, "BACH2": 0.4, "RALGPS2": 0.5,
        "POU2F2": 0.6, "EAF2": 0.6
      },
      "out": {"B": 1}
    },
    {
      "name": "immunoglobulin",
      "bias": 0,
      "genes": {
        "IGKC": 1.1, "IGLC1": 0.9, "IGLC2": 0.9, "IGLC3": 0.9,
        "IGHM": 1.2, "IGHD": 1, "IGHA1": 1.1, "IGHA2": 1.1,
        "IGHG1": 1.1, "IGHG2": 1.1, "IGHG3": 1.1, "IGHG4": 1.1,
        "IGKV3-20": 0.5, "IGKV4-1": 0.5, "IGKV1-5": 0.5,
        "IGKV1-39": 0.5, "IGKV3-11": 0.5, "IGKV3-15": 0.5,
        "IGLV2-14": 0.5, "IGLV3-1": 0.5, "IGLV1-44": 0.5,
        "IGLV1-51": 0.5, "IGLV3-21": 0.5, "IGHV3-23": 0.5,
        "IGHV3-30": 0.5, "IGHV4-34": 0.5
      },
      "out": {"B": 0.8, "Plasma": 0.7}
    },
    {
      "name": "immunoglobulin_cap",
      "bias": -4,
      "genes": {
        "IGKC": 1.1, "IGLC1": 0.9, "IGLC2": 0.9, "IGLC3": 0.9,
        "IGHM": 1.2, "IGHD": 1, "IGHA1": 1.1, "IGHA2": 1.1,
        "IGHG1": 1.1, "IGHG2": 1.1, "IGHG3": 1.1, "IGHG4": 1.1,
        "IGKV3-20": 0.5, "IGKV4-1": 0.5, "IGKV1-5": 0.5,
        "IGKV1-39": 0.5, "IGKV3-11": 0.5, "IGKV3-15": 0.5,
        "IGLV2-14": 0.5, "IGLV3-1": 0.5, "IGLV1-44": 0.5,
        "IGLV1-51": 0.5, "IGLV3-21": 0.5, "IGHV3-23": 0.5,
        "IGHV3-30": 0.5, "IGHV4-34": 0.5
      },
      "out": {"B": -0.8, "Plasma": -0.7}
    },
    {
      "name": "plasma_identity",
      "bias": 0,
      "genes": {
        "MZB1": 3.2, "JCHAIN": 2.4, "DERL3": 3.3,
        "TNFRSF17": 3.4, "SDC1": 2.5, "SLAMF7": 1.3,
        "PRDM1": 1.5, "IRF4": 0.8, "ELL2": 1.7,
        "TENT5C": 1.5, "CD38": 1
      },
      "out": {"Plasma": 1, "B": -0.18}
    },
    {
      "name": "plasma_secretory_load",
      "bias": -4,
      "genes": {
        "XBP1": 1.6, "FKBP11": 2, "TXNDC5": 1.7,
        "HSPA5": 0.8, "HSP90B1": 0.7, "CALR": 0.7,
        "PPIB": 0.4, "PDIA6": 0.7, "PDIA4": 0.7,
        "PRDX4": 0.8, "SDF2L1": 0.7, "SSR4": 0.6,
        "SEC11C": 0.6, "SEC61B": 0.3, "ERP29": 0.6,
        "RRBP1": 0.7, "MANF": 0.5, "CRELD2": 0.5
      },
      "out": {"Plasma": 0.9}
    },
    {
      "name": "T_identity",
      "bias": 0,
      "genes": {
        "CD3D": 2.5, "CD3E": 2.5, "CD3G": 1.5,
        "TRAC": 2.5, "TRBC1": 2, "TRBC2": 2,
        "BCL11B": 1, "TRAT1": 1, "CD6": 0.8,
        "SKAP1": 0.8, "LAT": 0.3, "LCK": 0.5,
        "CD2": 0.4, "CD7": 0.4, "CD247": 0.3
      },
      "out": {
        "CD4T": 1, "CD8T": 1, "NK": -0.4, "DC": -0.15,
        "B": -0.08, "Plasma": -0.08,
        "Monocyte": -0.12, "Macrophage": -0.12
      }
    },
    {
      "name": "T_identity_cap",
      "bias": -11,
      "genes": {
        "CD3D": 2.5, "CD3E": 2.5, "CD3G": 1.5,
        "TRAC": 2.5, "TRBC1": 2, "TRBC2": 2,
        "BCL11B": 1, "TRAT1": 1, "CD6": 0.8,
        "SKAP1": 0.8, "LAT": 0.3, "LCK": 0.5,
        "CD2": 0.4, "CD7": 0.4, "CD247": 0.3
      },
      "out": {
        "CD4T": -1, "CD8T": -1, "NK": 0.4, "DC": 0.15,
        "B": 0.08, "Plasma": 0.08,
        "Monocyte": 0.12, "Macrophage": 0.12
      }
    },
    {
      "name": "T_accessory",
      "bias": 0,
      "genes": {
        "IL32": 0.7, "LTB": 0.5, "PTPRCAP": 0.6,
        "CD52": 0.3, "GIMAP7": 0.8, "GIMAP4": 0.6,
        "GIMAP5": 0.4, "GIMAP1": 0.4,
        "LINC00861": 0.6, "LINC01871": 0.6,
        "ITK": 0.7, "FYB1": 0.3, "ZAP70": 0.4,
        "ICAM3": 0.3, "EVL": 0.3, "CAMK4": 0.5
      },
      "out": {"CD4T": 0.9, "CD8T": 0.9}
    },
    {
      "name": "CD8_coreceptor",
      "bias": 0,
      "genes": {"CD8A": 4, "CD8B": 5.5},
      "out": {"CD8T": 1, "CD4T": -0.35}
    },
    {
      "name": "helper_resting_memory",
      "bias": 0,
      "genes": {
        "IL7R": 1.8, "CCR7": 1, "LEF1": 0.8, "TCF7": 0.7,
        "AQP3": 1.5, "LTB": 0.4, "PIK3IP1": 0.6,
        "NOSIP": 0.3, "LDHB": 0.25, "TXNIP": 0.2,
        "RORA": 0.4, "KLRB1": 0.5, "IL4R": 1,
        "GATA3": 1.2, "CD27": 0.3
      },
      "out": {"CD4T": 1, "CD8T": 0.15}
    },
    {
      "name": "helper_resting_memory_cap",
      "bias": -5,
      "genes": {
        "IL7R": 1.8, "CCR7": 1, "LEF1": 0.8, "TCF7": 0.7,
        "AQP3": 1.5, "LTB": 0.4, "PIK3IP1": 0.6,
        "NOSIP": 0.3, "LDHB": 0.25, "TXNIP": 0.2,
        "RORA": 0.4, "KLRB1": 0.5, "IL4R": 1,
        "GATA3": 1.2, "CD27": 0.3
      },
      "out": {"CD4T": -1, "CD8T": -0.15}
    },
    {
      "name": "helper_regulatory_activation",
      "bias": -0.5,
      "genes": {
        "CTLA4": 1.6, "TNFRSF4": 1.2, "TNFRSF18": 0.9,
        "TIGIT": 0.35, "BATF": 0.35, "IL4R": 0.5, "GATA3": 0.7
      },
      "out": {"CD4T": 0.9}
    },
    {
      "name": "cytotoxic_program",
      "bias": 0,
      "genes": {
        "CCL5": 1.6, "NKG7": 1.6, "CST7": 1, "GZMA": 0.9,
        "PRF1": 1.2, "CTSW": 0.7, "GZMB": 1, "GZMH": 1.2,
        "GZMM": 0.6, "FGFBP2": 1.1, "GNLY": 1.2,
        "GZMK": 1.3, "CCL4": 0.5, "CCL3": 0.2
      },
      "out": {"CD8T": 0.65, "NK": 0.8, "CD4T": -0.22, "B": -0.1}
    },
    {
      "name": "cytotoxic_program_cap",
      "bias": -7,
      "genes": {
        "CCL5": 1.6, "NKG7": 1.6, "CST7": 1, "GZMA": 0.9,
        "PRF1": 1.2, "CTSW": 0.7, "GZMB": 1, "GZMH": 1.2,
        "GZMM": 0.6, "FGFBP2": 1.1, "GNLY": 1.2,
        "GZMK": 1.3, "CCL4": 0.5, "CCL3": 0.2
      },
      "out": {"CD8T": -0.65, "NK": -0.8, "CD4T": 0.22, "B": 0.1}
    },
    {
      "name": "NK_identity",
      "bias": 0,
      "genes": {
        "KLRD1": 2.3, "KLRF1": 2.5, "GNLY": 3,
        "XCL1": 2, "XCL2": 2, "KLRC1": 1.8, "KLRC2": 1.8,
        "KIR3DL1": 1.8, "S1PR5": 2, "SH2D1B": 2.2,
        "NCR3": 1.5, "FGFBP2": 1.3, "FCGR3A": 0.9,
        "IL2RB": 1.2, "CD160": 1, "ADGRG1": 0.7,
        "SPON2": 0.7, "HOPX": 0.3
      },
      "out": {"NK": 1, "CD4T": -0.1, "CD8T": -0.05, "DC": -0.05}
    },
    {
      "name": "NK_identity_cap",
      "bias": -14,
      "genes": {
        "KLRD1": 2.3, "KLRF1": 2.5, "GNLY": 3,
        "XCL1": 2, "XCL2": 2, "KLRC1": 1.8, "KLRC2": 1.8,
        "KIR3DL1": 1.8, "S1PR5": 2, "SH2D1B": 2.2,
        "NCR3": 1.5, "FGFBP2": 1.3, "FCGR3A": 0.9,
        "IL2RB": 1.2, "CD160": 1, "ADGRG1": 0.7,
        "SPON2": 0.7, "HOPX": 0.3
      },
      "out": {"NK": -1, "CD4T": 0.1, "CD8T": 0.05, "DC": 0.05}
    },
    {
      "name": "NK_innate_context",
      "bias": -1.5,
      "genes": {
        "TYROBP": 1.5, "FCER1G": 1.5, "HCST": 0.5,
        "FCGR3A": 1, "KLRD1": 1.2, "NKG7": 1.2, "IL2RB": 0.8,
        "CD3D": -2, "CD3E": -2, "TRAC": -2,
        "LYZ": -2, "CST3": -1.4, "AIF1": -1.2,
        "CTSS": -1, "CD68": -1.2
      },
      "out": {"NK": 1.1}
    },
    {
      "name": "myeloid_identity",
      "bias": 0,
      "genes": {
        "LYZ": 2, "CST3": 1.3, "AIF1": 1.4, "CTSS": 1.2,
        "LST1": 1, "TYROBP": 0.5, "FCER1G": 0.5,
        "CYBB": 0.8, "SPI1": 0.5, "LILRB1": 0.4,
        "LILRB2": 0.6, "CD68": 0.8, "CTSD": 0.5,
        "PSAP": 0.3, "LGALS3": 0.6, "HCK": 0.6,
        "FGR": 0.4, "ITGAM": 0.6, "FCGR2A": 0.6,
        "MS4A7": 0.8, "MS4A6A": 0.5
      },
      "out": {
        "Monocyte": 1, "Macrophage": 1, "DC": 0.6,
        "NK": -0.12, "B": -0.12, "Plasma": -0.06,
        "CD4T": -0.2, "CD8T": -0.2
      }
    },
    {
      "name": "myeloid_identity_cap",
      "bias": -9,
      "genes": {
        "LYZ": 2, "CST3": 1.3, "AIF1": 1.4, "CTSS": 1.2,
        "LST1": 1, "TYROBP": 0.5, "FCER1G": 0.5,
        "CYBB": 0.8, "SPI1": 0.5, "LILRB1": 0.4,
        "LILRB2": 0.6, "CD68": 0.8, "CTSD": 0.5,
        "PSAP": 0.3, "LGALS3": 0.6, "HCK": 0.6,
        "FGR": 0.4, "ITGAM": 0.6, "FCGR2A": 0.6,
        "MS4A7": 0.8, "MS4A6A": 0.5
      },
      "out": {
        "Monocyte": -1, "Macrophage": -1, "DC": -0.6,
        "NK": 0.12, "B": 0.12, "Plasma": 0.06,
        "CD4T": 0.2, "CD8T": 0.2
      }
    },
    {
      "name": "monocyte_inflammatory",
      "bias": 0,
      "genes": {
        "S100A8": 2.2, "S100A9": 2, "S100A12": 2.2,
        "FCN1": 3, "VCAN": 2.5, "RETN": 2,
        "TREM1": 1.5, "FPR1": 1.2, "CSF3R": 1.4,
        "IL1B": 0.8, "CXCL8": 0.6, "EREG": 0.5, "NLRP3": 0.5
      },
      "out": {"Monocyte": 1, "Macrophage": 0.05, "DC": -0.25}
    },
    {
      "name": "monocyte_inflammatory_cap",
      "bias": -12,
      "genes": {
        "S100A8": 2.2, "S100A9": 2, "S100A12": 2.2,
        "FCN1": 3, "VCAN": 2.5, "RETN": 2,
        "TREM1": 1.5, "FPR1": 1.2, "CSF3R": 1.4,
        "IL1B": 0.8, "CXCL8": 0.6, "EREG": 0.5, "NLRP3": 0.5
      },
      "out": {"Monocyte": -1, "Macrophage": -0.05, "DC": 0.25}
    },
    {
      "name": "monocyte_differentiation",
      "bias": 0,
      "genes": {
        "CD14": 2.2, "LILRA5": 2, "CD300E": 2,
        "MNDA": 1.2, "SERPINA1": 0.7, "LILRB2": 0.8,
        "PLBD1": 0.6, "MCEMP1": 0.9, "SLC11A1": 0.6,
        "CLEC7A": 0.5, "SELL": 0.3, "CFP": 0.5
      },
      "out": {"Monocyte": 1, "Macrophage": 0.2, "DC": -0.1}
    },
    {
      "name": "nonclassical_monocyte_context",
      "bias": -2.5,
      "genes": {
        "FCGR3A": 1.8, "MS4A7": 1.4, "LST1": 1.2,
        "IFITM3": 1, "SERPINA1": 0.7, "AIF1": 0.5,
        "LILRB1": 0.5, "RHOC": 0.3, "SAT1": 0.2,
        "C1QA": -1, "C1QB": -1, "C1QC": -1,
        "APOC1": -2, "APOE": -1.5, "MRC1": -1.5,
        "CD163": -1.5, "VSIG4": -2, "MARCO": -2,
        "MSR1": -1.5, "SPP1": -1, "GPNMB": -1.5
      },
      "out": {"Monocyte": 1.2}
    },
    {
      "name": "macrophage_identity",
      "bias": 0,
      "genes": {
        "C1QA": 2.2, "C1QB": 2.2, "C1QC": 2.2,
        "APOE": 2, "APOC1": 2.3, "CD163": 2,
        "MRC1": 2.5, "VSIG4": 3, "MARCO": 3,
        "MSR1": 2, "CD5L": 3, "STAB1": 2,
        "CSF1R": 1.2, "MAFB": 1, "MAF": 0.6, "FGL2": 0.5
      },
      "out": {"Macrophage": 1, "Monocyte": -0.18, "DC": -0.15}
    },
    {
      "name": "macrophage_identity_cap",
      "bias": -16,
      "genes": {
        "C1QA": 2.2, "C1QB": 2.2, "C1QC": 2.2,
        "APOE": 2, "APOC1": 2.3, "CD163": 2,
        "MRC1": 2.5, "VSIG4": 3, "MARCO": 3,
        "MSR1": 2, "CD5L": 3, "STAB1": 2,
        "CSF1R": 1.2, "MAFB": 1, "MAF": 0.6, "FGL2": 0.5
      },
      "out": {"Macrophage": -1, "Monocyte": 0.18, "DC": 0.15}
    },
    {
      "name": "macrophage_tissue_lipid_lysosome",
      "bias": -2.5,
      "genes": {
        "LPL": 1.6, "FABP4": 2, "GPNMB": 2, "SPP1": 2.2,
        "APOC2": 1.5, "LIPA": 0.7, "LGMN": 0.7,
        "ACP5": 0.7, "CTSD": 0.6, "CTSB": 0.4,
        "CTSL": 0.5, "ASAH1": 0.5, "LGALS3": 0.5,
        "PLIN2": 1, "ABCA1": 1.2, "SLC40A1": 1.5,
        "HMOX1": 0.8, "CYP27A1": 1.2, "SELENOP": 1.5,
        "CCL18": 2.5, "CCL2": 0.5, "DAB2": 1.2,
        "CPM": 0.8, "RNASE1": 0.8
      },
      "out": {"Macrophage": 1.1}
    },
    {
      "name": "DC_antigen_presentation_context",
      "bias": -3.3,
      "genes": {
        "CD74": 1.3, "HLA-DRA": 1.2, "HLA-DRB1": 1.2,
        "HLA-DPA1": 1, "HLA-DPB1": 1, "HLA-DQA1": 1.2,
        "HLA-DQB1": 1.2, "HLA-DRB5": 0.8, "HLA-DQA2": 1.3,
        "HLA-DMA": 0.7, "HLA-DMB": 0.7, "CIITA": 1,
        "MS4A1": -2, "CD79A": -1.5, "CD79B": -1.5,
        "CD19": -2, "CD22": -1.5, "IGKC": -0.5, "IGLC2": -0.5,
        "CD3D": -1.5, "CD3E": -1.5, "TRAC": -1.5,
        "TRBC1": -1, "TRBC2": -1,
        "MZB1": -1, "DERL3": -2, "JCHAIN": -0.5,
        "C1QA": -0.5, "C1QB": -0.5, "C1QC": -0.5,
        "APOC1": -0.7, "MRC1": -1, "VSIG4": -1,
        "MARCO": -1, "SPP1": -0.7,
        "S100A8": -0.7, "S100A9": -0.7, "FCN1": -0.7,
        "VCAN": -0.7, "FCGR3A": -0.8, "CD14": -0.5
      },
      "out": {"DC": 1.6}
    },
    {
      "name": "conventional_DC_markers",
      "bias": 0,
      "genes": {
        "CD1C": 4.8, "CLEC10A": 4.5, "DNASE1L3": 3.3,
        "THBD": 1.5, "HLA-DQA2": 0.7
      },
      "out": {"DC": 1.2}
    },
    {
      "name": "DC_processing_context",
      "bias": -3.5,
      "genes": {
        "IRF8": 1.6, "PLD3": 1.2, "CPVL": 1.2,
        "CST3": 1, "LGMN": 1, "HLA-DQA2": 1.2,
        "LY86": 1, "CD83": 1, "RELB": 0.7,
        "RNASET2": 0.5, "C1orf162": 0.5,
        "TMEM176A": 0.9, "TMEM176B": 0.9,
        "S100A8": -2, "S100A9": -2, "FCN1": -2, "VCAN": -1.5,
        "C1QA": -1.3, "C1QB": -1.3, "C1QC": -1.3,
        "APOC1": -1.5, "APOE": -1, "MRC1": -1.5, "CD163": -1.2,
        "MS4A1": -2, "CD79A": -2, "CD79B": -1,
        "CD3D": -2, "CD3E": -2, "GNLY": -2, "NKG7": -1,
        "FCGR3A": -0.8, "LST1": -0.5
      },
      "out": {"DC": 1.2}
    },
    {
      "name": "plasmacytoid_DC_context",
      "bias": -2.5,
      "genes": {
        "TCF4": 3, "IL3RA": 3, "PLD4": 2.5, "GZMB": 2.7,
        "SPIB": 1.7, "IRF7": 1.2, "JCHAIN": 1.1,
        "ITM2C": 1.7, "PTGDS": 1.3, "BCL11A": 1.3,
        "IRF8": 1, "BST2": 0.7,
        "NKG7": -2.5, "GNLY": -3, "PRF1": -2,
        "KLRD1": -2, "CCL5": -2,
        "CD3D": -2, "CD3E": -2, "MS4A1": -2, "CD79B": -2,
        "IGKC": -1.5, "IGLC1": -1.2, "IGLC2": -1.2, "IGLC3": -1.2,
        "DERL3": -3, "TNFRSF17": -3, "SDC1": -2,
        "FKBP11": -1, "XBP1": -0.5
      },
      "out": {"DC": 1.4, "Plasma": -0.15, "NK": -0.15}
    },
    {
      "name": "mature_migratory_DC",
      "bias": -2.2,
      "genes": {
        "LAMP3": 4.5, "FSCN1": 4, "CCR7": 1.6,
        "CCL17": 3, "IDO1": 2.5, "CD83": 1.6,
        "RELB": 1.2, "BIRC3": 0.5,
        "CD3D": -2, "CD3E": -2, "TRAC": -2,
        "MS4A1": -2, "CD79A": -1.5, "CD79B": -1.5,
        "CD163": -1.2, "C1QA": -0.8, "C1QB": -0.8, "C1QC": -0.8
      },
      "out": {"DC": 1.2}
    }
  ],
  "type_bias": {
    "B": -0.5,
    "Plasma": -1.5,
    "CD4T": 0.4,
    "CD8T": -0.4,
    "NK": -0.6,
    "Monocyte": 0,
    "Macrophage": -0.7,
    "DC": -1.2
  }
}
```