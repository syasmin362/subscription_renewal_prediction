
"""
Builds a leakage-safe feature set from customer observed prior to the billing cycle.

"""
def clean_total_charges(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    median_tc = df.loc[df["tenure"] > 1, "TotalCharges"].median()
    df.loc[(df["TotalCharges"].isna()) & (df["tenure"] <= 1), "TotalCharges"] = 0
    df["TotalCharges"].fillna(median_tc, inplace=True)
    
    return df

