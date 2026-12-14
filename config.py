from pathlib import Path

RANDOM_STATE = 42
FIRST_YEAR, LAST_YEAR = 2000, 2021     # 2022'de 'renew' %67 eksik oldugu icin dislandi
TRAIN_END = 2017                       # zamansal ayrim: train 2000-2017, test 2018-2021

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "wdi_raw.csv"
FIG_DIR = ROOT / "reports" / "figures"

TARGET = "log_co2"
FEATURES = ["log_gdp", "log_gdp_sq", "urban", "industry", "renew", "trade", "agri"]
SERIES = {"EN.GHG.CO2.PC.CE.AR5": "co2", "NY.GDP.PCAP.KD": "gdp", "SP.URB.TOTL.IN.ZS": "urban",
          "NV.IND.TOTL.ZS": "industry", "EG.FEC.RNEW.ZS": "renew", "NE.TRD.GNFS.ZS": "trade",
          "NV.AGR.TOTL.ZS": "agri"}
AGGREGATES = set("AFE AFW ARB CEB CSS EAP EAR EAS ECA ECS EMU EUU FCS HIC HPC IBD IBT IDA IDB IDX INX "
                 "LAC LCN LDC LIC LMC LMY LTE MEA MIC MNA NAC OED OSS PRE PSS PST SAS SSA SSF SST TEA "
                 "TEC TLA TMN TSA TSS UMC WLD".split())
