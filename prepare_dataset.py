import pandas as pd

# Load datasets
forest = pd.read_csv("data\API_AG.LND.FRST.K2_DS2_en_csv_v2_5088.csv", skiprows=4)
co2 = pd.read_csv("data\API_EN.ATM.CO%E2%82%82E.KT_DS57_en_csv_v2_6099.csv", skiprows=4)
agri = pd.read_csv("data\API_AG.LND.AGRI.ZS_DS2_en_csv_v2_696.csv", skiprows=4)
pop = pd.read_csv("data\API_EN.POP.DNST_DS2_en_csv_v2_460.csv", skiprows=4)

# Choose specific year (example: 2020)
year = "2020"

forest = forest[["Country Name", year]]
co2 = co2[["Country Name", year]]
agri = agri[["Country Name", year]]
pop = pop[["Country Name", year]]

# Rename columns
forest.columns = ["Country", "Forest_Area"]
co2.columns = ["Country", "CO2_Emissions"]
agri.columns = ["Country", "Agricultural_Land"]
pop.columns = ["Country", "Population_Density"]

# Merge all datasets
df = forest.merge(co2, on="Country") \
           .merge(agri, on="Country") \
           .merge(pop, on="Country")

# Remove missing values
df = df.dropna()

# Create proxy biomass variable
# (Since real biomass not directly available in World Bank,
# we approximate biomass from forest area)
df["Biomass"] = df["Forest_Area"] * 0.5

# Save final dataset
df.to_csv("data/final_forest_dataset.csv", index=False)

print("Final dataset created successfully.")