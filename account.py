import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize DataFrames to None to prevent NameError if loading fails
sxxp_constituents_df = None
sxxp_esg_df = None
sxxp_financials_df = None
esg_fields_df = None
kpis_per_industry_df = None

# --- 1. Data Loading ---
# Load the provided Excel files into pandas DataFrames
# IMPORTANT: The user has specified explicit local file paths and sheet names.
# Ensure these paths are correct for your local machine where you are running this script.
try:
    sxxp_constituents_df = pd.read_excel('/Users/romiyal/Python/Account/SXXP constituents.xlsx', sheet_name='Sheet1')
    sxxp_esg_df = pd.read_excel('/Users/romiyal/Python/Account/SXXP ESG.xlsx', sheet_name='Sheet1')
    sxxp_financials_df = pd.read_excel('/Users/romiyal/Python/Account/SXXP financials.xlsx', sheet_name='Sheet1')
    esg_fields_df = pd.read_excel('/Users/romiyal/Python/Account/ESG fields.xlsx', sheet_name='ESG fields')
    kpis_per_industry_df = pd.read_excel('/Users/romiyal/Python/Account/ESG fields.xlsx', sheet_name='KPIs per industry')

    print("All data files loaded successfully using specified local Excel paths.")
except FileNotFoundError as e:
    print(f"Error loading file: {e}. Please ensure the files exist at the specified local paths.")
    print("Double-check the file names, extensions (.xlsx), and directory structure.")
except Exception as e:
    print(f"An unexpected error occurred during file loading: {e}")

# Check if essential dataframes are loaded before proceeding
if sxxp_constituents_df is None or sxxp_esg_df is None or sxxp_financials_df is None:
    print("\nEssential dataframes could not be loaded. Cannot proceed with analysis.")
else:
    # Display initial information about the dataframes
    print("\n--- Initial Data Info ---")
    print("SXXP Constituents:")
    print(sxxp_constituents_df.info())
    print("\nSXXP ESG:")
    print(sxxp_esg_df.info())
    print("\nSXXP Financials:")
    print(sxxp_financials_df.info())

    # --- 2. Data Preprocessing and Company Selection ---

    # Rename columns for easier access
    # For SXXP Constituents, 'TRBC Industry Group Code' is the relevant column for filtering
    sxxp_constituents_df.rename(columns={'RIC': 'RIC', 'TRBC Industry Group Code': 'TRBC Industry Group', 'Company Common Name': 'Company Name'}, inplace=True)

    # Rename 'Year' to 'Date' in ESG and Financials dataframes and convert to datetime
    sxxp_esg_df.rename(columns={'Year': 'Date'}, inplace=True)
    sxxp_financials_df.rename(columns={'Year': 'Date'}, inplace=True)

    # Convert 'Date' (which was 'Year') to datetime objects, assuming start of the year
    sxxp_esg_df['Date'] = pd.to_datetime(sxxp_esg_df['Date'], format='%Y')
    sxxp_financials_df['Date'] = pd.to_datetime(sxxp_financials_df['Date'], format='%Y')

    # Filter out Banking and Insurance sectors from SXXP constituents
    # TRBC industry groups to exclude: 551010, 553010, 551020, 556010
    excluded_trbc_codes = [551010, 553010, 551020, 556010]
    eligible_companies_df = sxxp_constituents_df[
        ~sxxp_constituents_df['TRBC Industry Group'].isin(excluded_trbc_codes)
    ].copy() # Use .copy() to avoid SettingWithCopyWarning

    print(f"\nNumber of companies before exclusion: {len(sxxp_constituents_df)}")
    print(f"Number of eligible companies after excluding Banking/Insurance: {len(eligible_companies_df)}")

    # Choose a single company for analysis.
    # For reproducibility, let's pick the first eligible company.
    # In a real scenario, you might want to pick one with sufficient data points.
    if not eligible_companies_df.empty:
        selected_company_ric = eligible_companies_df['RIC'].iloc[0]
        selected_company_name = eligible_companies_df['Company Name'].iloc[0]
        selected_company_industry = eligible_companies_df['TRBC Industry Group'].iloc[0]
        print(f"\nSelected company for analysis: {selected_company_name} (RIC: {selected_company_ric}, Industry: {selected_company_industry})")
    else:
        print("No eligible companies found after filtering. Please check the data and TRBC codes.")
        print("Cannot proceed with company-specific analysis.")
        # Do not exit, allow script to continue and report further errors naturally.

    # --- 3. Data Extraction and Merging for the Selected Company ---

    # Proceed only if a company was selected
    if 'selected_company_ric' in locals():
        # Pivot ESG data to get 'ESG Score' as a column
        # Assuming 'Code' column in sxxp_esg_df contains 'ESG Score'
        company_esg_df_long = sxxp_esg_df[sxxp_esg_df['RIC'] == selected_company_ric].copy()
        company_esg_df = company_esg_df_long.pivot_table(index=['RIC', 'Date'], columns='Code', values='Value').reset_index()
        company_esg_df.rename(columns={'ESG Score': 'ESG_Score'}, inplace=True) # Ensure this matches the actual 'Code' value for ESG Score
        company_esg_df.sort_values(by='Date', inplace=True)

        # Pivot Financial data to get financial metrics as columns
        # Assuming 'Code' column in sxxp_financials_df contains 'EBITDA', 'Total Assets', 'Total Debt', 'Enterprise Value'
        company_financials_df_long = sxxp_financials_df[sxxp_financials_df['RIC'] == selected_company_ric].copy()
        company_financials_df = company_financials_df_long.pivot_table(index=['RIC', 'Date'], columns='Code', values='Value').reset_index()

        # Rename financial columns to standardized names if necessary
        # Check actual column names after pivoting and adjust this mapping if needed
        financial_col_map = {
            'EBITDA': 'EBITDA', # Assuming 'EBITDA' is the code for EBITDA
            'Total Assets': 'Total Assets', # Assuming 'Total Assets' is the code for Total Assets
            'Total Debt': 'Total Debt', # Assuming 'Total Debt' is the code for Total Debt
            'Enterprise Value': 'Enterprise Value' # Assuming 'Enterprise Value' is the code for Enterprise Value
        }
        # Check if the keys in financial_col_map exist in company_financials_df.columns
        actual_financial_cols_after_pivot = company_financials_df.columns.tolist()
        for old_col, new_col in list(financial_col_map.items()): # Use list() to iterate over a copy
            if old_col not in actual_financial_cols_after_pivot:
                print(f"Warning: Expected financial column '{old_col}' not found after pivoting. Please check the 'Code' values in your SXXP financials data.")
                del financial_col_map[old_col] # Remove from map if not found

        company_financials_df.rename(columns=financial_col_map, inplace=True)
        company_financials_df.sort_values(by='Date', inplace=True)

        # Merge ESG and Financial dataframes on 'RIC', 'Date'
        # Use an outer merge to keep all dates from both series, then fill missing values if necessary
        merged_df = pd.merge(company_esg_df, company_financials_df, on=['RIC', 'Date'], how='outer')
        merged_df.sort_values(by='Date', inplace=True)

        print(f"\nMerged DataFrame for {selected_company_name} (RIC: {selected_company_ric}):")
        print(merged_df.head())
        print(merged_df.info())

        # --- 4. Feature Engineering: Control Variables and Rates of Variation ---

        # Ensure numerical columns are of numeric type, coercing errors to NaN
        numeric_cols = ['ESG_Score', 'EBITDA', 'Total Assets', 'Total Debt', 'Enterprise Value']
        for col in numeric_cols:
            if col in merged_df.columns:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
            else:
                print(f"Warning: Column '{col}' not found in merged_df. Skipping numeric conversion.")


        # Drop rows where essential financial data is missing for calculations
        # Only drop if the columns actually exist after merging/pivoting
        required_cols_for_dropna = ['EBITDA', 'Total Assets', 'Total Debt', 'Enterprise Value', 'ESG_Score']
        existing_required_cols = [col for col in required_cols_for_dropna if col in merged_df.columns]
        if len(existing_required_cols) == len(required_cols_for_dropna):
            merged_df.dropna(subset=existing_required_cols, inplace=True)
        else:
            print(f"Warning: Not all required columns for calculations found. Missing: {list(set(required_cols_for_dropna) - set(existing_required_cols))}")
            # If essential columns are missing, subsequent calculations will fail or be inaccurate.
            # Consider adding an exit here if these columns are strictly necessary.

        # Calculate Control Variables
        # Ensure 'Total Assets' and 'Enterprise Value' exist and are not zero to avoid division by zero or log(0)
        if 'Enterprise Value' in merged_df.columns and 'Total Assets' in merged_df.columns and (merged_df['Total Assets'] != 0).all():
            merged_df['Tobins_Q'] = merged_df['Enterprise Value'] / merged_df['Total Assets']
        else:
            merged_df['Tobins_Q'] = np.nan
            print("Warning: 'Tobins_Q' could not be calculated due to missing 'Enterprise Value' or 'Total Assets', or division by zero.")

        if 'Total Assets' in merged_df.columns and (merged_df['Total Assets'] > 0).all(): # Ensure positive for log
            merged_df['Firm_Size'] = np.log(merged_df['Total Assets'])
        else:
            merged_df['Firm_Size'] = np.nan
            print("Warning: 'Firm_Size' could not be calculated due to missing 'Total Assets' or non-positive values.")

        if 'Total Debt' in merged_df.columns and 'Total Assets' in merged_df.columns and (merged_df['Total Assets'] != 0).all():
            merged_df['Leverage'] = merged_df['Total Debt'] / merged_df['Total Assets']
        else:
            merged_df['Leverage'] = np.nan
            print("Warning: 'Leverage' could not be calculated due to missing 'Total Debt' or 'Total Assets', or division by zero.")


        # Calculate Rates of Variation ($\delta_i(V)=\frac{V_{i}-V_{i-1}}{V_{i-1}}$)
        # Ensure data is sorted by date before calculating variations
        merged_df.sort_values(by='Date', inplace=True)

        # Define a function to calculate rate of variation
        def calculate_variation_rate(series):
            return series.pct_change()

        # Only calculate deltas for columns that actually exist
        if 'ESG_Score' in merged_df.columns:
            merged_df['delta_ESG_Score'] = calculate_variation_rate(merged_df['ESG_Score'])
        else:
            merged_df['delta_ESG_Score'] = np.nan
            print("Warning: 'delta_ESG_Score' could not be calculated as 'ESG_Score' column is missing.")

        if 'EBITDA' in merged_df.columns:
            merged_df['delta_EBITDA'] = calculate_variation_rate(merged_df['EBITDA'])
        else:
            merged_df['delta_EBITDA'] = np.nan
            print("Warning: 'delta_EBITDA' could not be calculated as 'EBITDA' column is missing.")

        if 'Tobins_Q' in merged_df.columns:
            merged_df['delta_Tobins_Q'] = calculate_variation_rate(merged_df['Tobins_Q'])
        else:
            merged_df['delta_Tobins_Q'] = np.nan

        if 'Firm_Size' in merged_df.columns:
            merged_df['delta_Firm_Size'] = calculate_variation_rate(merged_df['Firm_Size'])
        else:
            merged_df['delta_Firm_Size'] = np.nan

        if 'Leverage' in merged_df.columns:
            merged_df['delta_Leverage'] = calculate_variation_rate(merged_df['Leverage'])
        else:
            merged_df['delta_Leverage'] = np.nan


        # Drop rows which have NaN for essential delta calculations for regression/hypothesis testing
        # Check if the delta columns exist before dropping NaNs
        essential_delta_cols = ['delta_ESG_Score', 'delta_EBITDA']
        existing_essential_delta_cols = [col for col in essential_delta_cols if col in merged_df.columns]
        if len(existing_essential_delta_cols) == len(essential_delta_cols):
            merged_df.dropna(subset=existing_essential_delta_cols, inplace=True)
        else:
            print(f"Warning: Not all essential delta columns found. Missing: {list(set(essential_delta_cols) - set(existing_essential_delta_cols))}")
            print("Cannot proceed with hypothesis testing or regression without these delta values.")


        print("\nDataFrame after Feature Engineering:")
        print(merged_df.head())
        print(merged_df.info())

        # --- 5. Data Cleaning: Handling Outliers (Basic approach) ---
        # A simple way to handle outliers is to cap them or remove them.
        # For rates of variation, extreme values can skew results.
        # Let's cap variations at a reasonable percentile (e.g., 1st and 99th percentile)
        # This is a basic approach; more sophisticated methods might be needed depending on data distribution.

        # Define columns for which to cap outliers
        delta_cols = ['delta_ESG_Score', 'delta_EBITDA', 'delta_Tobins_Q', 'delta_Firm_Size', 'delta_Leverage']
        # Filter for columns that actually exist in the DataFrame
        existing_delta_cols = [col for col in delta_cols if col in merged_df.columns and not merged_df[col].empty]

        for col in existing_delta_cols:
            lower_bound = merged_df[col].quantile(0.01)
            upper_bound = merged_df[col].quantile(0.99)
            merged_df[col] = np.where(merged_df[col] < lower_bound, lower_bound, merged_df[col])
            merged_df[col] = np.where(merged_df[col] > upper_bound, upper_bound, merged_df[col])
            print(f"Capped outliers for {col} between {lower_bound:.4f} and {upper_bound:.4f}")

        print("\nDataFrame after Outlier Capping:")
        print(merged_df.describe())

        # --- 6. Hypothesis Testing ---

        # Only proceed if essential delta columns are available and not empty
        if 'delta_ESG_Score' in merged_df.columns and 'delta_EBITDA' in merged_df.columns and not merged_df[['delta_ESG_Score', 'delta_EBITDA']].empty:
            # Compare means of delta_ESG_Score and delta_EBITDA using an independent t-test
            # Assuming these are independent samples, which they are as they represent different metrics.
            print("\n--- Hypothesis Testing: Comparing Means (T-test) ---")
            t_stat_mean, p_value_mean = stats.ttest_ind(merged_df['delta_ESG_Score'], merged_df['delta_EBITDA'], equal_var=False) # Welch's t-test
            print(f"T-statistic for means: {t_stat_mean:.4f}")
            print(f"P-value for means: {p_value_mean:.4f}")

            if p_value_mean < 0.05:
                print("Conclusion: Reject the null hypothesis. There is a significant difference in the means of ESG Score variation and EBITDA variation.")
            else:
                print("Conclusion: Fail to reject the null hypothesis. There is no significant difference in the means of ESG Score variation and EBITDA variation.")

            # Compare variances of delta_ESG_Score and delta_EBITDA using an F-test (Levene's test is more robust to non-normality)
            print("\n--- Hypothesis Testing: Comparing Variances (Levene's Test) ---")
            levene_stat, p_value_variance = stats.levene(merged_df['delta_ESG_Score'], merged_df['delta_EBITDA'])
            print(f"Levene statistic for variances: {levene_stat:.4f}")
            print(f"P-value for variances: {p_value_variance:.4f}")

            if p_value_variance < 0.05:
                print("Conclusion: Reject the null hypothesis. There is a significant difference in the variances of ESG Score variation and EBITDA variation.")
            else:
                print("Conclusion: Fail to reject the null hypothesis. There is no significant difference in the variances of ESG Score variation and EBITDA variation.")

            # Visualizations for distributions
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            sns.histplot(merged_df['delta_ESG_Score'], kde=True, color='skyblue')
            plt.title('Distribution of ESG Score Variation')
            plt.xlabel('Delta ESG Score')
            plt.ylabel('Frequency')

            plt.subplot(1, 2, 2)
            sns.histplot(merged_df['delta_EBITDA'], kde=True, color='lightcoral')
            plt.title('Distribution of EBITDA Variation')
            plt.xlabel('Delta EBITDA')
            plt.ylabel('Frequency')
            plt.tight_layout()
            plt.show()
        else:
            print("\nSkipping Hypothesis Testing: Essential delta columns for ESG Score and EBITDA are not available or are empty.")

        # --- 7. Linear Regressions ---

        # Only proceed if essential delta columns are available and not empty
        if 'delta_ESG_Score' in merged_df.columns and 'delta_EBITDA' in merged_df.columns and not merged_df[['delta_ESG_Score', 'delta_EBITDA']].empty:
            # Define dependent and independent variables
            Y = merged_df['delta_EBITDA']
            X_esg = merged_df['delta_ESG_Score']

            # Model 1: ESG variation only
            print("\n--- Linear Regression: Model 1 (ESG Variation Only) ---")
            X1 = sm.add_constant(X_esg) # Add a constant (intercept) to the independent variable
            model1 = sm.OLS(Y, X1, missing='drop') # missing='drop' handles NaNs by dropping rows
            results1 = model1.fit()
            print(results1.summary())

            # Model 2: ESG variation with Control Variables
            print("\n--- Linear Regression: Model 2 (ESG Variation with Control Variables) ---")
            # Ensure all control variables are present and not NaN for the regression
            control_vars_present = [col for col in ['delta_Tobins_Q', 'delta_Firm_Size', 'delta_Leverage'] if col in merged_df.columns]
            X2_cols = ['delta_ESG_Score'] + control_vars_present

            if len(X2_cols) > 1 and not merged_df[X2_cols].empty: # Ensure there's more than just ESG for Model 2
                X2_data = merged_df[X2_cols].dropna()
                Y2_data = merged_df.loc[X2_data.index, 'delta_EBITDA'] # Align Y with X2_data's index

                if not X2_data.empty and not Y2_data.empty:
                    X2 = sm.add_constant(X2_data)
                    model2 = sm.OLS(Y2_data, X2, missing='drop')
                    results2 = model2.fit()
                    print(results2.summary())
                else:
                    print("Not enough data points to run Model 2 after dropping NaNs for control variables.")
                    results2 = None # Set to None if model can't be run
            else:
                print("Skipping Model 2: Not enough control variables present or data is empty after selection.")
                results2 = None
        else:
            print("\nSkipping Linear Regressions: Essential delta columns for ESG Score and EBITDA are not available or are empty.")
            results1 = None # Ensure results1 is None if regressions are skipped
            results2 = None

        # --- 8. Monte-Carlo Simulations ---

        # Only proceed if at least Model 1 was successfully run
        if results1:
            # Use Model 2 (with control variables) if it was successfully run, otherwise use Model 1
            if results2 and not results2.params.empty:
                best_model_results = results2
                print("\n--- Monte Carlo Simulation using Model 2 (with control variables) ---")
                # Extract coefficients from the chosen model
                intercept = best_model_results.params['const']
                beta_esg = best_model_results.params['delta_ESG_Score']
                # Handle cases where control variables might not be in the params if they were dropped
                beta_tobins_q = best_model_results.params.get('delta_Tobins_Q', 0)
                beta_firm_size = best_model_results.params.get('delta_Firm_Size', 0)
                beta_leverag = best_model_results.params.get('delta_Leverage', 0)
                print(f"Using Model 2 coefficients: Intercept={intercept:.4f}, ESG={beta_esg:.4f}, Tobin's Q={beta_tobins_q:.4f}, Firm Size={beta_firm_size:.4f}, Leverage={beta_leverag:.4f}")
            else:
                best_model_results = results1
                print("\n--- Monte Carlo Simulation using Model 1 (ESG variation only) ---")
                intercept = best_model_results.params['const']
                beta_esg = best_model_results.params['delta_ESG_Score']
                beta_tobins_q = 0 # Not applicable for Model 1
                beta_firm_size = 0 # Not applicable for Model 1
                beta_leverag = 0 # Not applicable for Model 1
                print(f"Using Model 1 coefficients: Intercept={intercept:.4f}, ESG={beta_esg:.4f}")


            # Assumptions for Monte Carlo Simulation:
            # 1. Number of years: 10 years
            # 2. Number of simulations: 10000
            # 3. Distribution of independent variables: We will assume they follow a normal distribution
            #    based on the historical mean and standard deviation from our data.
            #    This is a simplification; in reality, you might use more complex distributions or
            #    time-series models.
            # 4. Error term: Assumed to be normally distributed with mean 0 and standard deviation
            #    equal to the standard error of the regression residuals.

            num_years = 10
            num_simulations = 10000

            # Calculate historical means and standard deviations for simulation
            # Ensure these columns exist before calculating mean/std
            mean_esg_delta = merged_df['delta_ESG_Score'].mean() if 'delta_ESG_Score' in merged_df.columns else 0
            std_esg_delta = merged_df['delta_ESG_Score'].std() if 'delta_ESG_Score' in merged_df.columns else 0.01 # Default small std if missing

            mean_tobins_q_delta = merged_df['delta_Tobins_Q'].mean() if 'delta_Tobins_Q' in merged_df.columns else 0
            std_tobins_q_delta = merged_df['delta_Tobins_Q'].std() if 'delta_Tobins_Q' in merged_df.columns else 0.01

            mean_firm_size_delta = merged_df['delta_Firm_Size'].mean() if 'delta_Firm_Size' in merged_df.columns else 0
            std_firm_size_delta = merged_df['delta_Firm_Size'].std() if 'delta_Firm_Size' in merged_df.columns else 0.01

            mean_leverage_delta = merged_df['delta_Leverage'].mean() if 'delta_Leverage' in merged_df.columns else 0
            std_leverage_delta = merged_df['delta_Leverage'].std() if 'delta_Leverage' in merged_df.columns else 0.01

            # Standard error of the residuals from the best model
            std_error_residuals = best_model_results.resid.std() if not best_model_results.resid.empty else 0.01 # Default small std if no residuals

            simulated_total_costs_benefits = []

            print("\nStarting Monte Carlo Simulation...")
            for _ in range(num_simulations):
                simulated_delta_ebitda_per_year = []
                for year in range(num_years):
                    # Simulate delta_ESG_Score
                    sim_delta_esg = np.random.normal(mean_esg_delta, std_esg_delta)

                    # Simulate control variables (if applicable)
                    sim_delta_tobins_q = np.random.normal(mean_tobins_q_delta, std_tobins_q_delta) if beta_tobins_q != 0 else 0
                    sim_delta_firm_size = np.random.normal(mean_firm_size_delta, std_firm_size_delta) if beta_firm_size != 0 else 0
                    sim_delta_leverage = np.random.normal(mean_leverage_delta, std_leverage_delta) if beta_leverag != 0 else 0

                    # Predict delta_EBITDA using the regression equation
                    # Only add error if std_error_residuals is not zero
                    sim_error = np.random.normal(0, std_error_residuals) if std_error_residuals > 0 else 0

                    predicted_delta_ebitda = (
                        intercept +
                        beta_esg * sim_delta_esg +
                        beta_tobins_q * sim_delta_tobins_q +
                        beta_firm_size * sim_delta_firm_size +
                        beta_leverag * sim_delta_leverage +
                        sim_error
                    )
                    simulated_delta_ebitda_per_year.append(predicted_delta_ebitda)

                # The "total cost (or benefit)" over 10 years can be interpreted as the cumulative
                # effect of these annual variations. If EBITDA is positive, a positive delta means benefit,
                # a negative delta means cost.
                # For simplicity, let's sum the simulated annual delta_EBITDA values.
                # A more complex model might involve projecting actual EBITDA values.
                total_cost_benefit_simulation = sum(simulated_delta_ebitda_per_year)
                simulated_total_costs_benefits.append(total_cost_benefit_simulation)

            print("Monte Carlo Simulation completed.")

            # Analyze and comment on Monte Carlo results
            simulated_total_costs_benefits = np.array(simulated_total_costs_benefits)

            print("\n--- Monte Carlo Simulation Results ---")
            print(f"Mean simulated total cost/benefit over 10 years: {simulated_total_costs_benefits.mean():.4f}")
            print(f"Median simulated total cost/benefit over 10 years: {np.median(simulated_total_costs_benefits):.4f}")
            print(f"Standard deviation of simulated total cost/benefit: {simulated_total_costs_benefits.std():.4f}")
            print(f"95% Confidence Interval: ({np.percentile(simulated_total_costs_benefits, 2.5):.4f}, {np.percentile(simulated_total_costs_benefits, 97.5):.4f})")

            # Plotting the distribution of simulated total costs/benefits
            plt.figure(figsize=(10, 6))
            sns.histplot(simulated_total_costs_benefits, kde=True, color='purple')
            plt.title('Distribution of Simulated Total Cost/Benefit of ESG Management (10 Years)')
            plt.xlabel('Total Delta EBITDA')
            plt.ylabel('Frequency')
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.show()

            print("\n--- Analysis and Comments ---")
            print("The code performs the following steps:")
            print("1. **Data Loading:** Loads all necessary Excel files into pandas DataFrames.")
            print("2. **Company Selection:** Filters out Banking and Insurance sectors and selects the first eligible company for analysis.")
            print("3. **Data Merging:** Merges ESG scores and financial data for the selected company based on RIC and Date.")
            print("4. **Feature Engineering:**")
            print("   - Calculates Tobin's Q, Firm Size (natural log of total assets), and Leverage.")
            print("   - Computes the rate of variation ($\delta_i(V)$) for ESG Score, EBITDA, and all control variables.")
            print("   - Handles initial NaN values resulting from variation calculations.")
            print("5. **Data Cleaning:** Implements a basic outlier capping method for variation rates to mitigate extreme values.")
            print("6. **Hypothesis Testing:**")
            print("   - Performs an independent t-test (Welch's) to compare the means of ESG Score variation and EBITDA variation.")
            print("   - Conducts Levene's test to compare the variances of these two series.")
            print("   - Visualizes the distributions of ESG and EBITDA variations using histograms.")
            print("   - Provides conclusions based on the p-values of these tests.")
            print("7. **Linear Regressions:**")
            print("   - **Model 1:** Regresses EBITDA variation on ESG Score variation only.")
            print("   - **Model 2:** Regresses EBITDA variation on ESG Score variation, including control variables (Tobin's Q, Firm Size, Leverage).")
            print("   - Prints the summary of each regression model, including coefficients, R-squared, p-values, etc.")
            print("8. **Monte Carlo Simulations:**")
            print("   - Selects the best performing model (Model 2 if successful, otherwise Model 1) for simulation.")
            print("   - Defines assumptions for the simulation, including 10 years and 10,000 iterations.")
            print("   - Assumes independent variables and error terms follow normal distributions based on historical data.")
            print("   - Simulates annual delta_EBITDA values for 10 years across 10,000 scenarios.")
            print("   - Calculates the total (cumulative) cost/benefit over 10 years for each simulation.")
            print("   - Presents key statistics (mean, median, std dev, 95% CI) of the simulated total cost/benefit.")
            print("   - Visualizes the distribution of the simulated total cost/benefit using a histogram.")

            print("\n**Comments on Results:**")
            print("- **Hypothesis Tests:** The t-test and Levene's test indicate whether the variations in ESG score and EBITDA have statistically different means and variances. A significant p-value (typically < 0.05) suggests a difference.")
            print("- **Linear Regressions:** The regression summaries show the strength and direction of the relationship between ESG score variations and EBITDA variations. The R-squared value indicates how much of the variance in EBITDA variation is explained by the model. The p-values for coefficients indicate their statistical significance.")
            print("- **Monte Carlo Simulation:** The simulation provides a probabilistic forecast of the total economic impact (cost or benefit) of ESG management over a decade. The mean and median give the expected outcome, while the standard deviation and confidence interval indicate the range of possible outcomes and the associated risk/uncertainty. A positive mean suggests an expected benefit, while a negative mean suggests an expected cost. The width of the confidence interval reflects the volatility of the predicted outcomes.")
            print("\n**Further Improvements/Considerations:**")
            print("- **Data Quality:** Thorough data cleaning and outlier detection/treatment are crucial. The current outlier capping is basic.")
            print("- **Distribution Assumptions:** The Monte Carlo simulation assumes normal distributions for variables. More advanced analysis might involve fitting other distributions (e.g., Student's t, log-normal) or using bootstrapping if historical data is limited.")
            print("- **Model Selection:** More rigorous model selection criteria (e.g., AIC, BIC, cross-validation) could be used for regression.")
            print("- **Time-Series Aspects:** The current model treats observations as independent. For time-series data, incorporating autoregressive (ARIMA) or GARCH models might be more appropriate for forecasting variations, especially for Monte Carlo.")
            print("- **Specific ESG Factors:** The document mentions exploring specific ESG fields (e.g., 'Water Use To Revenues'). This code focuses on the aggregate ESG score. A deeper analysis could involve regressing EBITDA on specific ESG sub-components.")
            print("- **Initial EBITDA Value:** For a more precise 'total cost/benefit', the simulation could start with the company's current EBITDA and apply the simulated delta_EBITDA cumulatively, then express the final value relative to the initial. This would require an initial EBITDA value to be provided.")
        else:
            print("\nSkipping Monte Carlo Simulation: No valid regression model could be trained.")
