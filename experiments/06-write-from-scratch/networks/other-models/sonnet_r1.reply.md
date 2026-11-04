I built the weights by hand from known marker genes and made no use of data. Each unit is a gated marker panel. A negative bias means it fires only when several panel genes are in the top 200.

- **B:** MS4A1, CD79A/B, BANK1, CD19, FCER2, TCL1A, IGHM, IGHD.
- **Plasma:** JCHAIN, MZB1, XBP1, DERL3, TNFRSF17, PRDM1, immunoglobulin genes.
- **T cells:** a general CD3/TRAC unit plus CD4 markers (IL7R, CCR7, TCF7, CTLA4) and CD8 markers (CD8A/B, GZMK).
- **NK vs CD8T:** a shared cytotoxic unit, plus an NK unit built on KLRF1, FGFBP2, SPON2, GNLY and NCR3.
- **Monocyte:** S100A8/9/12, FCN1, VCAN, CD14.
- **Macrophage:** C1Q genes, APOE, MRC1, CD163, MARCO.
- **DC:** CD1C, CLEC10A, LAMP3, CCL17, IDO1, HLA-DQ.
- **Myeloid vs lymphoid:** a general myeloid unit pushes toward the three myeloid classes and away from lymphoid ones.

I added some negative output weights between confusable pairs, such as B and DC, Monocyte and Macrophage, and CD4T and CD8T. I did not tune any of this, so the weights are untested guesses.

```json
{"units": [
{"name":"B","bias":-2,"genes":{"MS4A1":2,"CD79A":2,"CD79B":1.5,"BANK1":2,"CD19":1.5,"CD22":1.5,"FCER2":1.5,"TCL1A":1.5,"VPREB3":1.5,"IGHM":1.5,"IGHD":1.5,"CD37":0.5,"CD74":0.3,"HLA-DRA":0.3,"LTB":0.3,"SPIB":1,"CR2":1,"TNFRSF13C":1.5,"POU2F2":1,"CD72":1,"BLK":1},"out":{"B":1.5,"DC":-0.5,"Plasma":-0.3}},
{"name":"Plasma","bias":-3,"genes":{"JCHAIN":2,"MZB1":2,"XBP1":1.5,"IGHA1":1.5,"IGHG1":1.5,"IGKC":1,"IGLC2":1,"IGLC3":1,"IGLC1":1,"SSR4":1,"DERL3":2,"TNFRSF17":2,"PRDM1":1.5,"SDC1":1.5,"FKBP11":1.5,"SEC11C":1.5,"CD38":1,"IGHA2":1.5,"IGHG2":1.5,"IGHG3":1.5,"IGHG4":1.5,"IGHM":0.5},"out":{"Plasma":1.5,"B":-0.5}},
{"name":"Tgen","bias":-2.5,"genes":{"CD3E":1.5,"CD3D":1.5,"CD3G":1.5,"TRAC":1.5,"TRBC1":1,"TRBC2":1,"IL32":1,"IL7R":1,"BCL11B":1,"CD2":1,"LCK":1},"out":{"CD4T":0.5,"CD8T":0.5,"NK":-0.5,"Monocyte":-0.5,"Macrophage":-0.5,"DC":-0.5,"B":-0.5,"Plasma":-0.5}},
{"name":"CD4","bias":-2,"genes":{"IL7R":1.5,"CCR7":1,"TCF7":1,"LEF1":1,"SELL":1,"LTB":1,"CTLA4":1.5,"TNFRSF4":1.5,"KLRB1":1,"FYB1":0.5,"ZFP36L2":0.5},"out":{"CD4T":1.5,"CD8T":-0.5}},
{"name":"CD8","bias":-2,"genes":{"CD8A":2,"CD8B":2,"GZMK":1.5,"CCL5":1,"GZMH":1,"GZMA":1,"NKG7":0.7,"CST7":0.7,"KLRD1":0.7},"out":{"CD8T":1.5,"CD4T":-0.7}},
{"name":"Cytotox","bias":-3,"genes":{"CCL5":1,"NKG7":1,"GZMA":1,"CST7":1,"CTSW":1,"KLRD1":1,"PRF1":1,"CCL4":1},"out":{"CD8T":0.5,"NK":0.5,"CD4T":-0.5}},
{"name":"NK","bias":-2.5,"genes":{"GNLY":1.5,"KLRF1":2,"FGFBP2":2,"SPON2":2,"GZMB":1.5,"PRF1":1,"FCGR3A":1,"TYROBP":1,"FCER1G":1,"KLRC1":2,"NCR3":2,"XCL2":1.5,"XCL1":1.5,"TRDC":1.5,"MATK":1.5,"CLIC3":1.5,"CD247":0.5},"out":{"NK":1.5,"CD8T":-0.5,"CD4T":-0.5}},
{"name":"Mono","bias":-3,"genes":{"LYZ":1,"S100A8":1.5,"S100A9":1.5,"S100A12":2,"FCN1":2,"VCAN":2,"CD14":1,"MNDA":1.5,"CSTA":1.5,"SERPINA1":1,"IL1B":1,"CXCL8":1,"EREG":1.5,"NAMPT":1,"THBS1":1,"S100A6":0.3,"LST1":0.7,"AIF1":0.7},"out":{"Monocyte":1.5,"Macrophage":-0.3}},
{"name":"Macro","bias":-3,"genes":{"C1QA":2,"C1QB":2,"C1QC":2,"APOE":1.5,"APOC1":1.5,"CD68":1,"CD163":1.5,"MRC1":2,"MS4A7":1.5,"MARCO":2,"VSIG4":2,"MSR1":1.5,"FABP4":2,"GPNMB":1.5,"LGMN":1,"SPP1":1,"CCL18":1.5,"RNASE1":1.5,"SELENOP":1,"LPL":1.5,"ACP5":1,"CD5L":1.5,"MS4A6A":1,"NPC2":0.5,"CTSD":0.5,"PSAP":0.3,"GRN":0.3},"out":{"Macrophage":1.5,"Monocyte":-0.5,"DC":-0.3}},
{"name":"Myeloid","bias":-3,"genes":{"CST3":1,"CTSS":1,"TYROBP":0.5,"FCER1G":0.5,"AIF1":1,"SPI1":1,"LYZ":1,"PSAP":0.5,"CD68":1,"LST1":1},"out":{"Monocyte":0.4,"Macrophage":0.4,"DC":0.4,"CD4T":-0.3,"CD8T":-0.3,"B":-0.3,"Plasma":-0.3}},
{"name":"DC","bias":-3,"genes":{"CD1C":2,"CLEC10A":2,"HLA-DQA1":1,"HLA-DQB1":1,"HLA-DPA1":0.5,"HLA-DPB1":0.5,"HLA-DRB1":0.5,"LAMP3":2,"CCL17":2,"IRF8":1,"IDO1":2,"IL3RA":1.5,"ITGAX":1,"FSCN1":1.5,"CCR7":0.5,"APOBEC3A":1.5,"CD83":0.5,"IFI30":0.5,"BIRC3":1,"GPR183":0.5,"CD74":0.3,"HLA-DRA":0.3},"out":{"DC":1.5,"Monocyte":-0.3}}
],
"type_bias":{"B":0,"Plasma":0,"CD4T":0,"CD8T":0,"NK":0,"Monocyte":0,"Macrophage":0,"DC":0}}
```