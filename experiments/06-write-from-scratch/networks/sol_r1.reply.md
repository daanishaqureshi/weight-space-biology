I relied on canonical lineage markers, emphasizing combinations rather than single genes. Thresholded programs distinguish cytotoxic T cells from NK cells, antibody-secreting cells from B cells, and monocytes from tissue macrophages and dendritic cells. Ribosomal and general housekeeping genes receive no weight.

```json
{
  "units": [
    {
      "name": "T_lineage",
      "bias": 0,
      "genes": {
        "CD3D": 1.2,
        "CD3E": 1.2,
        "TRAC": 1.2,
        "CD3G": 1,
        "TRBC1": 0.8,
        "TRBC2": 0.8,
        "LCK": 0.5,
        "BCL11B": 0.5,
        "CD247": 0.35,
        "CD2": 0.35,
        "CD7": 0.2
      },
      "out": {
        "CD4T": 1,
        "CD8T": 1,
        "NK": -0.65,
        "B": -0.2,
        "Plasma": -0.2,
        "Monocyte": -0.35,
        "Macrophage": -0.35,
        "DC": -0.35
      }
    },
    {
      "name": "T_accessory",
      "bias": 0,
      "genes": {
        "TRAT1": 0.8,
        "CD6": 0.7,
        "SKAP1": 0.5,
        "ITK": 0.5,
        "LTB": 0.4,
        "IL32": 0.35,
        "LIME1": 0.3,
        "PTPRCAP": 0.25,
        "CD52": 0.2
      },
      "out": {
        "CD4T": 0.7,
        "CD8T": 0.7
      }
    },
    {
      "name": "CD8_alpha",
      "bias": 0,
      "genes": {
        "CD8A": 1
      },
      "out": {
        "CD8T": 3,
        "CD4T": -1.5,
        "NK": 0.1
      }
    },
    {
      "name": "CD8_beta",
      "bias": 0,
      "genes": {
        "CD8B": 1
      },
      "out": {
        "CD8T": 4,
        "CD4T": -2,
        "NK": -1.5
      }
    },
    {
      "name": "Shared_cytotoxic_program",
      "bias": 0,
      "genes": {
        "NKG7": 1.1,
        "CCL5": 1,
        "GNLY": 0.8,
        "FGFBP2": 0.7,
        "GZMH": 0.6,
        "GZMK": 0.55,
        "PRF1": 0.55,
        "CST7": 0.5,
        "GZMA": 0.45,
        "GZMB": 0.4,
        "CTSW": 0.4
      },
      "out": {
        "CD8T": 0.6,
        "NK": 0.8,
        "CD4T": -0.1,
        "B": -0.15,
        "Plasma": -0.15
      }
    },
    {
      "name": "Helper_T_program",
      "bias": 0,
      "genes": {
        "IL7R": 1.5,
        "AQP3": 0.8,
        "GATA3": 0.8,
        "KLRB1": 0.7,
        "IL4R": 0.5,
        "LTB": 0.45,
        "S100A4": 0.45,
        "RORA": 0.4,
        "CCR7": 0.4,
        "TCF7": 0.25,
        "LEF1": 0.2
      },
      "out": {
        "CD4T": 1,
        "CD8T": 0.1
      }
    },
    {
      "name": "Naive_helper_without_CD8",
      "bias": -0.7,
      "genes": {
        "CCR7": 0.7,
        "TCF7": 0.7,
        "LEF1": 0.7,
        "SELL": 0.3,
        "PIK3IP1": 0.3,
        "NOSIP": 0.2,
        "LTB": 0.2,
        "TRAC": 0.2,
        "CD3D": 0.2,
        "TXNIP": 0.15,
        "CD8A": -2,
        "CD8B": -3,
        "NKG7": -0.8,
        "CCL5": -0.6,
        "FCER1G": -0.8,
        "TYROBP": -0.8,
        "LYZ": -0.7,
        "CD79A": -1,
        "MS4A1": -1,
        "JCHAIN": -1,
        "MZB1": -1
      },
      "out": {
        "CD4T": 1,
        "CD8T": 0.2
      }
    },
    {
      "name": "Regulatory_helper_T",
      "bias": -0.6,
      "genes": {
        "CTLA4": 1,
        "TNFRSF4": 1,
        "TNFRSF18": 0.8,
        "TIGIT": 0.5,
        "IL32": 0.2,
        "CD8A": -1.5,
        "CD8B": -2,
        "NKG7": -0.7,
        "GNLY": -1,
        "TYROBP": -0.5
      },
      "out": {
        "CD4T": 1
      }
    },
    {
      "name": "NK_receptors",
      "bias": 0,
      "genes": {
        "GNLY": 1.8,
        "KLRD1": 1.2,
        "KLRF1": 0.9,
        "NKG7": 0.8,
        "NCR3": 0.8,
        "SH2D1B": 0.8,
        "KLRC1": 0.6,
        "XCL1": 0.6,
        "XCL2": 0.6,
        "FCER1G": 0.6,
        "KLRC2": 0.5,
        "TYROBP": 0.5,
        "FCGR3A": 0.5,
        "S1PR5": 0.5,
        "IL2RB": 0.4,
        "TRAC": -1,
        "CD3D": -1,
        "CD3E": -1,
        "TRBC1": -0.5,
        "TRBC2": -0.5,
        "CD8B": -0.8
      },
      "out": {
        "NK": 1
      }
    },
    {
      "name": "NK_innate_adapters_without_myeloid",
      "bias": -0.8,
      "genes": {
        "TYROBP": 1,
        "FCER1G": 1,
        "GNLY": 0.8,
        "FCGR3A": 0.6,
        "NKG7": 0.5,
        "HCST": 0.4,
        "CST7": 0.3,
        "CD3D": -1,
        "CD3E": -1,
        "TRAC": -1,
        "LYZ": -1,
        "CTSS": -0.7,
        "HLA-DRA": -0.5,
        "CD74": -0.5,
        "C1QA": -1,
        "S100A9": -0.6
      },
      "out": {
        "NK": 1.2
      }
    },
    {
      "name": "Cytotoxic_T_combination",
      "bias": -2.2,
      "genes": {
        "NKG7": 1.2,
        "CCL5": 1.2,
        "GZMK": 0.8,
        "GZMA": 0.6,
        "CST7": 0.5,
        "CTSW": 0.5,
        "CD8B": 0.5,
        "PRF1": 0.4,
        "CD3D": 0.4,
        "CD3E": 0.4,
        "TRAC": 0.4,
        "CD8A": 0.4,
        "GNLY": 0.3
      },
      "out": {
        "CD8T": 0.75
      }
    },
    {
      "name": "Memory_cytotoxic_T",
      "bias": -1.4,
      "genes": {
        "GZMK": 1.4,
        "CCL5": 0.7,
        "CD8A": 0.5,
        "CD8B": 0.5,
        "GZMA": 0.4,
        "CST7": 0.4,
        "CD3D": 0.3,
        "CD3E": 0.3,
        "TRAC": 0.3,
        "TRBC2": 0.15,
        "IL7R": -0.3,
        "KLRB1": -0.4,
        "FCER1G": -0.8,
        "TYROBP": -0.7,
        "GNLY": -0.5
      },
      "out": {
        "CD8T": 1.1
      }
    },
    {
      "name": "B_lineage",
      "bias": 0,
      "genes": {
        "MS4A1": 2,
        "CD79A": 1.7,
        "CD79B": 1.5,
        "CD19": 1,
        "CD22": 0.9,
        "BANK1": 0.8,
        "CD72": 0.7,
        "BLK": 0.65,
        "CD37": 0.25,
        "CD74": 0.1
      },
      "out": {
        "B": 1,
        "Plasma": 0.1,
        "CD4T": -0.2,
        "CD8T": -0.2,
        "NK": -0.2,
        "Monocyte": -0.2,
        "Macrophage": -0.2,
        "DC": -0.3
      }
    },
    {
      "name": "B_immunoglobulin_and_naive_program",
      "bias": 0,
      "genes": {
        "IGHM": 0.9,
        "IGHD": 0.9,
        "FCMR": 0.8,
        "TCL1A": 0.8,
        "VPREB3": 0.8,
        "TNFRSF13C": 0.8,
        "IGKC": 0.6,
        "IGLC1": 0.6,
        "IGLC2": 0.6,
        "IGLC3": 0.6,
        "FCRLA": 0.6,
        "FAM30A": 0.5,
        "LINC00926": 0.5,
        "POU2AF1": 0.4,
        "CD79A": 0.4,
        "MS4A1": 0.4,
        "JCHAIN": -0.7,
        "MZB1": -1,
        "DERL3": -0.8
      },
      "out": {
        "B": 0.95,
        "Plasma": 0.1
      }
    },
    {
      "name": "B_identity_support",
      "bias": 0,
      "genes": {
        "CD22": 0.6,
        "CD19": 0.6,
        "CD72": 0.6,
        "BLK": 0.6,
        "BANK1": 0.6,
        "FCRLA": 0.6,
        "NIBAN3": 0.6,
        "TNFRSF13C": 0.6,
        "POU2AF1": 0.4,
        "RALGPS2": 0.4,
        "FAM30A": 0.4,
        "LINC00926": 0.4,
        "BACH2": 0.3,
        "POU2F2": 0.3,
        "EAF2": 0.3,
        "IGHD": 0.3
      },
      "out": {
        "B": 0.8,
        "DC": -0.1
      }
    },
    {
      "name": "Plasma_identity",
      "bias": 0,
      "genes": {
        "MZB1": 3,
        "DERL3": 2.6,
        "JCHAIN": 2.5,
        "TNFRSF17": 1.8,
        "SDC1": 1.6,
        "FKBP11": 1.1,
        "PRDM1": 1,
        "ELL2": 1,
        "XBP1": 0.9
      },
      "out": {
        "Plasma": 1,
        "B": -0.45,
        "DC": -0.1,
        "CD4T": -0.15,
        "CD8T": -0.15,
        "NK": -0.15,
        "Monocyte": -0.15,
        "Macrophage": -0.15
      }
    },
    {
      "name": "Plasma_secretory_machinery",
      "bias": -1.5,
      "genes": {
        "TXNDC5": 0.7,
        "SEC11C": 0.65,
        "FKBP11": 0.65,
        "PDIA4": 0.6,
        "SDF2L1": 0.55,
        "SSR4": 0.4,
        "HSP90B1": 0.4,
        "RRBP1": 0.4,
        "PDIA6": 0.35,
        "HERPUD1": 0.3,
        "SSR3": 0.3,
        "SSR2": 0.3,
        "SPCS2": 0.3,
        "PRDX4": 0.3,
        "ERLEC1": 0.3,
        "HSPA5": 0.25,
        "PPIB": 0.2,
        "SEC61B": 0.2,
        "KDELR2": 0.2,
        "SEL1L": 0.2
      },
      "out": {
        "Plasma": 0.9
      }
    },
    {
      "name": "Secreted_switched_immunoglobulin",
      "bias": -0.6,
      "genes": {
        "IGHA1": 1.2,
        "IGHA2": 1.1,
        "IGHG1": 0.9,
        "IGHG2": 0.9,
        "IGHG3": 0.8,
        "IGHG4": 0.8,
        "MZB1": 0.7,
        "JCHAIN": 0.6,
        "IGKC": 0.3,
        "IGLC1": 0.3,
        "IGLC2": 0.3,
        "IGLC3": 0.3,
        "MS4A1": -1.5,
        "CD79B": -0.7,
        "HLA-DRA": -0.3
      },
      "out": {
        "Plasma": 1,
        "B": 0.1
      }
    },
    {
      "name": "Coherent_plasma_program",
      "bias": -1.8,
      "genes": {
        "MZB1": 1,
        "JCHAIN": 1,
        "DERL3": 1,
        "SDC1": 0.7,
        "TNFRSF17": 0.7,
        "XBP1": 0.5,
        "FKBP11": 0.5,
        "TXNDC5": 0.4,
        "SSR4": 0.25,
        "MS4A1": -1.5,
        "CD79B": -0.7
      },
      "out": {
        "Plasma": 1.2,
        "B": -0.25
      }
    },
    {
      "name": "Myeloid_backbone",
      "bias": 0,
      "genes": {
        "TYROBP": 1,
        "LST1": 1,
        "AIF1": 0.8,
        "FCER1G": 0.8,
        "LYZ": 0.8,
        "CTSS": 0.4,
        "SPI1": 0.4,
        "LILRB2": 0.4,
        "CST3": 0.35,
        "LILRB1": 0.35,
        "CYBA": 0.3,
        "LGALS3": 0.3,
        "CTSB": 0.2
      },
      "out": {
        "Monocyte": 0.95,
        "Macrophage": 1,
        "DC": 0.45,
        "NK": 0.1,
        "B": -0.2,
        "Plasma": -0.2,
        "CD4T": -0.45,
        "CD8T": -0.45
      }
    },
    {
      "name": "Classical_monocyte",
      "bias": 0,
      "genes": {
        "S100A8": 2.3,
        "S100A9": 2.1,
        "FCN1": 1.7,
        "VCAN": 1.6,
        "S100A12": 1.5,
        "CD14": 0.8,
        "LILRA5": 0.5,
        "MNDA": 0.5,
        "LYZ": 0.4,
        "PLBD1": 0.4,
        "SELL": 0.3,
        "CTSD": 0.15
      },
      "out": {
        "Monocyte": 1,
        "Macrophage": -0.12,
        "DC": -0.3
      }
    },
    {
      "name": "Nonclassical_monocyte",
      "bias": -0.7,
      "genes": {
        "FCGR3A": 1,
        "MS4A7": 0.9,
        "LST1": 0.6,
        "MNDA": 0.45,
        "IFITM3": 0.4,
        "LILRB1": 0.4,
        "AIF1": 0.4,
        "SERPINA1": 0.4,
        "FGL2": 0.3,
        "MTSS1": 0.3,
        "SAT1": 0.1,
        "C1QA": -1,
        "C1QB": -1,
        "C1QC": -1,
        "APOE": -0.9,
        "APOC1": -0.7,
        "MRC1": -0.8,
        "CD163": -0.5,
        "VSIG4": -0.8,
        "MARCO": -0.7
      },
      "out": {
        "Monocyte": 0.95,
        "DC": -0.22
      }
    },
    {
      "name": "Inflammatory_monocyte_support",
      "bias": 0,
      "genes": {
        "IL1B": 0.9,
        "CXCL8": 0.9,
        "TREM1": 0.8,
        "EREG": 0.7,
        "NLRP3": 0.6,
        "FPR1": 0.6,
        "S100A9": 0.6,
        "S100A8": 0.6,
        "CD300E": 0.6,
        "IL1R2": 0.6,
        "CXCL2": 0.5,
        "CXCL3": 0.5,
        "C5AR1": 0.5,
        "RETN": 0.5,
        "CSF3R": 0.3,
        "CFP": 0.3,
        "CEBPB": 0.2,
        "CEBPD": 0.2
      },
      "out": {
        "Monocyte": 0.55,
        "Macrophage": 0.2
      }
    },
    {
      "name": "Monocyte_without_resident_program",
      "bias": -1,
      "genes": {
        "LYZ": 0.8,
        "LST1": 0.8,
        "TYROBP": 0.7,
        "FCN1": 0.6,
        "AIF1": 0.5,
        "S100A8": 0.5,
        "S100A9": 0.5,
        "FCGR3A": 0.4,
        "MS4A7": 0.4,
        "CD14": 0.4,
        "CTSS": 0.3,
        "HLA-DRA": -0.2,
        "CD74": -0.3,
        "C1QA": -0.7,
        "C1QB": -0.7,
        "C1QC": -0.7,
        "APOE": -0.8,
        "APOC1": -0.6,
        "CCL18": -0.8,
        "CD163": -0.4,
        "MRC1": -0.8,
        "VSIG4": -0.8,
        "MARCO": -0.7,
        "GPNMB": -0.5,
        "SPP1": -0.5,
        "CD1C": -1,
        "CLEC10A": -1.2
      },
      "out": {
        "Monocyte": 0.7
      }
    },
    {
      "name": "Macrophage_complement",
      "bias": 0,
      "genes": {
        "C1QA": 2,
        "C1QB": 2,
        "C1QC": 2,
        "VSIG4": 1.8,
        "APOE": 1.5,
        "APOC1": 1.5,
        "CD5L": 1.5,
        "CCL18": 1.4
      },
      "out": {
        "Macrophage": 1,
        "Monocyte": -0.25,
        "DC": -0.35
      }
    },
    {
      "name": "Macrophage_scavenger_receptors",
      "bias": 0,
      "genes": {
        "MRC1": 1.8,
        "MARCO": 1.8,
        "CD163": 1.5,
        "STAB1": 1.5,
        "MSR1": 1.3,
        "SLC40A1": 0.9,
        "LGMN": 0.6,
        "CD68": 0.5,
        "CSF1R": 0.5,
        "MAFB": 0.4,
        "CTSL": 0.35,
        "C5AR1": 0.3,
        "CTSB": 0.25,
        "CTSD": 0.2
      },
      "out": {
        "Macrophage": 1,
        "Monocyte": -0.1,
        "DC": -0.25
      }
    },
    {
      "name": "Macrophage_lipid_and_remodeling",
      "bias": 0,
      "genes": {
        "FABP4": 2.2,
        "LPL": 1.4,
        "GPNMB": 1.3,
        "SPP1": 1.3,
        "APOC2": 1.2,
        "ABCA1": 0.7,
        "LRP1": 0.6,
        "ACP5": 0.5,
        "CYP27A1": 0.5,
        "PLIN2": 0.4,
        "LGALS3": 0.35,
        "FABP5": 0.3,
        "LIPA": 0.3,
        "CTSZ": 0.25
      },
      "out": {
        "Macrophage": 1,
        "Monocyte": -0.1,
        "DC": -0.15
      }
    },
    {
      "name": "Resident_macrophage_support",
      "bias": 0,
      "genes": {
        "RNASE1": 1.1,
        "SELENOP": 1,
        "SLC40A1": 0.8,
        "DAB2": 0.7,
        "CD36": 0.7,
        "MAF": 0.6,
        "MSR1": 0.6,
        "FCGRT": 0.5,
        "MS4A7": 0.35,
        "CCL2": 0.3,
        "GLUL": 0.25
      },
      "out": {
        "Macrophage": 0.8
      }
    },
    {
      "name": "Coherent_C1Q_macrophage",
      "bias": -1,
      "genes": {
        "C1QA": 1,
        "C1QB": 1,
        "C1QC": 1,
        "APOE": 0.5,
        "APOC1": 0.5
      },
      "out": {
        "Macrophage": 0.9,
        "DC": -0.2,
        "Monocyte": -0.1
      }
    },
    {
      "name": "Antigen_presentation",
      "bias": -0.6,
      "genes": {
        "CD74": 0.8,
        "HLA-DRA": 0.7,
        "HLA-DRB1": 0.65,
        "HLA-DPA1": 0.55,
        "HLA-DPB1": 0.55,
        "HLA-DQA1": 0.45,
        "HLA-DQB1": 0.45,
        "CIITA": 0.4,
        "HLA-DMA": 0.35,
        "HLA-DMB": 0.35,
        "HLA-DQA2": 0.35,
        "HLA-DRB5": 0.3
      },
      "out": {
        "DC": 1,
        "B": 0.2,
        "Monocyte": 0.04,
        "Macrophage": 0.04
      }
    },
    {
      "name": "Conventional_DC2",
      "bias": 0,
      "genes": {
        "CD1C": 3,
        "CLEC10A": 2.8,
        "DNASE1L3": 0.8,
        "CPVL": 0.6,
        "TMEM176A": 0.5,
        "TMEM176B": 0.5,
        "CD302": 0.4,
        "CSTA": 0.35,
        "CLEC7A": 0.35,
        "CST3": 0.3,
        "IRF4": 0.25
      },
      "out": {
        "DC": 1,
        "B": 0.03,
        "Monocyte": -0.05,
        "Macrophage": -0.05
      }
    },
    {
      "name": "Conventional_DC1_support",
      "bias": -1,
      "genes": {
        "DNASE1L3": 1.6,
        "IRF8": 0.8,
        "THBD": 0.8,
        "IDO1": 0.6,
        "ID2": 0.5,
        "CPVL": 0.4,
        "CST3": 0.4,
        "HLA-DPA1": 0.35,
        "NAAA": 0.35,
        "GSN": 0.3,
        "IFI30": 0.3,
        "AIF1": 0.2
      },
      "out": {
        "DC": 0.85
      }
    },
    {
      "name": "Mature_migratory_DC",
      "bias": -0.7,
      "genes": {
        "LAMP3": 2.7,
        "FSCN1": 1.8,
        "IDO1": 1.3,
        "CCL17": 1.2,
        "CCR7": 1.1,
        "CD83": 0.6,
        "RELB": 0.6,
        "CD40": 0.4,
        "BIRC3": 0.3,
        "NFKB2": 0.3,
        "MARCKSL1": 0.3
      },
      "out": {
        "DC": 1,
        "Macrophage": 0.05
      }
    },
    {
      "name": "Plasmacytoid_DC_identity",
      "bias": -0.8,
      "genes": {
        "TCF4": 2.1,
        "IL3RA": 2,
        "GZMB": 1.5,
        "IRF7": 0.8,
        "SPIB": 0.8,
        "BCL11A": 0.5,
        "JCHAIN": 0.5,
        "IRF8": 0.4,
        "GNLY": -1.5,
        "NKG7": -1.5,
        "PRF1": -1,
        "CCL5": -1,
        "CST7": -0.7,
        "MS4A1": -1,
        "CD79B": -1,
        "MZB1": -0.3,
        "IGKC": -0.2
      },
      "out": {
        "DC": 1.4,
        "Plasma": -0.5,
        "NK": -0.15
      }
    },
    {
      "name": "GZMB_APC_without_cytotoxicity",
      "bias": -2,
      "genes": {
        "GZMB": 2,
        "IL3RA": 0.8,
        "TCF4": 0.7,
        "HLA-DRA": 0.5,
        "CD74": 0.5,
        "HLA-DPA1": 0.4,
        "HLA-DPB1": 0.4,
        "CST3": 0.4,
        "IRF7": 0.3,
        "NKG7": -2,
        "GNLY": -2,
        "PRF1": -1,
        "CCL5": -1,
        "CST7": -0.8,
        "IGKC": -0.6,
        "MZB1": -0.6,
        "JCHAIN": -0.2
      },
      "out": {
        "DC": 1.2
      }
    },
    {
      "name": "DC_APC_without_competing_lineage",
      "bias": -1.1,
      "genes": {
        "CST3": 0.7,
        "CD74": 0.55,
        "HLA-DRA": 0.5,
        "HLA-DRB1": 0.45,
        "HLA-DPA1": 0.4,
        "HLA-DPB1": 0.4,
        "HLA-DQA1": 0.3,
        "HLA-DQB1": 0.3,
        "LYZ": 0.3,
        "CTSS": 0.3,
        "FCER1G": 0.2,
        "C1QA": -0.8,
        "C1QB": -0.8,
        "C1QC": -0.8,
        "APOE": -1,
        "APOC1": -1,
        "CD163": -0.7,
        "MRC1": -0.8,
        "MS4A1": -1.5,
        "CD79A": -1,
        "CD79B": -1,
        "IGKC": -0.4,
        "S100A8": -1,
        "S100A9": -1,
        "FCN1": -0.9,
        "VCAN": -0.9,
        "FCGR3A": -1.2,
        "LST1": -0.65,
        "AIF1": -0.25,
        "GNLY": -1,
        "CD3D": -1
      },
      "out": {
        "DC": 0.9
      }
    },
    {
      "name": "Coherent_DC2_without_B_lineage",
      "bias": -1,
      "genes": {
        "CD1C": 1.5,
        "CLEC10A": 1.5,
        "CPVL": 0.5,
        "FCER1G": 0.3,
        "HLA-DRA": 0.25,
        "CD74": 0.25,
        "MS4A1": -1,
        "CD79A": -0.7,
        "CD79B": -1,
        "MRC1": -0.4,
        "C1QA": -0.4,
        "C1QB": -0.4,
        "C1QC": -0.4
      },
      "out": {
        "DC": 0.9
      }
    },
    {
      "name": "Coherent_classical_monocyte",
      "bias": -1.1,
      "genes": {
        "S100A8": 1,
        "S100A9": 1,
        "FCN1": 0.9,
        "VCAN": 0.9,
        "S100A12": 0.7,
        "C1QA": -0.5,
        "C1QB": -0.5,
        "C1QC": -0.5,
        "APOE": -0.5,
        "MRC1": -0.5
      },
      "out": {
        "Monocyte": 0.8,
        "DC": -0.15,
        "Macrophage": -0.05
      }
    }
  ],
  "type_bias": {
    "B": -0.4,
    "Plasma": -1.2,
    "CD4T": 0.6,
    "CD8T": -0.25,
    "NK": -0.9,
    "Monocyte": 0.3,
    "Macrophage": -0.7,
    "DC": -0.9
  }
}
```