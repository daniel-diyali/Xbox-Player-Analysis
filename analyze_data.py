import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Important for Mac!
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Load the dataset
df = pd.read_csv('player_behavior.csv')
df['join_date'] = pd.to_datetime(df['join_date'])
df['last_login_date'] = pd.to_datetime(df['last_login_date'])

print("="*80)
print("XBOX PLAYER BEHAVIOR ANALYSIS - Statistical Insights")
print("="*80)

# 1. CORRELATION ANALYSIS
print("\n1. CORRELATION ANALYSIS: Session Time vs Purchases")
print("-"*80)

paying_customers = df[df['is_paying_customer']]
correlation = paying_customers['session_time_minutes'].corr(paying_customers['in_game_purchase_usd'])
print(f"Pearson Correlation Coefficient: {correlation:.3f}")

corr_test = stats.pearsonr(paying_customers['session_time_minutes'], 
                            paying_customers['in_game_purchase_usd'])
print(f"P-value: {corr_test[1]:.6f}")
print(f"Interpretation: {'Strong' if abs(correlation) > 0.7 else 'Moderate' if abs(correlation) > 0.4 else 'Weak'} positive correlation")
print(f"Statistical Significance: {'Significant' if corr_test[1] < 0.05 else 'Not significant'} (p < 0.05)")

# 2. RETENTION ANALYSIS
print("\n2. RETENTION ANALYSIS: Weekly Cohort Retention")
print("-"*80)

df['cohort_week'] = df['join_date'].dt.to_period('W')
cohorts = df.groupby('cohort_week')

retention_data = []
for cohort_name, cohort_group in cohorts:
    cohort_start = cohort_group['join_date'].min()
    
    for week in range(1, 14):
        week_end = cohort_start + timedelta(weeks=week)
        
        if week_end > df['last_login_date'].max():
            break
            
        active_in_week = cohort_group[
            (cohort_group['last_login_date'] >= cohort_start + timedelta(weeks=week-1)) &
            (cohort_group['last_login_date'] <= week_end)
        ]
        
        retention_rate = (len(active_in_week) / len(cohort_group)) * 100
        
        retention_data.append({
            'cohort': str(cohort_name),
            'week': week,
            'retention_rate': retention_rate,
            'cohort_size': len(cohort_group)
        })

retention_df = pd.DataFrame(retention_data)

avg_retention = retention_df.groupby('week')['retention_rate'].mean()
print("\nAverage Retention Rates by Week:")
for week, rate in avg_retention.items():
    print(f"  Week {week:2d}: {rate:5.1f}%")

print(f"\nWeek 1 Retention: {avg_retention.iloc[0]:.1f}%")
print(f"Week 4 Retention: {avg_retention.iloc[3]:.1f}%")
print(f"Week 13 Retention: {avg_retention.iloc[-1]:.1f}%")
print(f"Retention Drop (Week 1 → Week 13): {avg_retention.iloc[0] - avg_retention.iloc[-1]:.1f} percentage points")

# 3. REGIONAL ANALYSIS
print("\n3. SEGMENTATION ANALYSIS: Regional Performance")
print("-"*80)

regional_stats = df.groupby('region').agg({
    'player_id': 'count',
    'session_time_minutes': 'mean',
    'in_game_purchase_usd': ['sum', 'mean'],
    'is_active': 'mean',
    'is_paying_customer': 'mean',
    'engagement_score': 'mean'
}).round(2)

regional_stats.columns = ['Total_Players', 'Avg_Session_Min', 'Total_Revenue', 
                          'Avg_Purchase', 'Active_Rate', 'Paying_Rate', 'Avg_Engagement']

print(regional_stats.to_string())

best_revenue_region = regional_stats['Total_Revenue'].idxmax()
best_engagement_region = regional_stats['Avg_Engagement'].idxmax()
print(f"\nHighest Revenue Region: {best_revenue_region} (${regional_stats.loc[best_revenue_region, 'Total_Revenue']:,.2f})")
print(f"Highest Engagement Region: {best_engagement_region} ({regional_stats.loc[best_engagement_region, 'Avg_Engagement']:.2f})")

# 4. PLAYER LEVEL ANALYSIS
print("\n4. PLAYER LEVEL ANALYSIS: Engagement by Experience")
print("-"*80)

df['level_tier'] = pd.cut(df['player_level'], 
                          bins=[0, 25, 50, 75, 100],
                          labels=['Beginner (1-25)', 'Intermediate (26-50)', 
                                 'Advanced (51-75)', 'Expert (76-100)'])

level_stats = df.groupby('level_tier').agg({
    'player_id': 'count',
    'session_time_minutes': 'mean',
    'in_game_purchase_usd': 'mean',
    'is_paying_customer': 'mean',
    'engagement_score': 'mean'
}).round(2)

level_stats.columns = ['Players', 'Avg_Session', 'Avg_Purchase', 'Paying_Rate', 'Engagement']
print(level_stats.to_string())

# 5. REVENUE ANALYSIS
print("\n5. REVENUE ANALYSIS: Purchase Distribution")
print("-"*80)

total_revenue = df['in_game_purchase_usd'].sum()
paying_customers_count = df['is_paying_customer'].sum()
conversion_rate = (paying_customers_count / len(df)) * 100

print(f"Total Revenue: ${total_revenue:,.2f}")
print(f"Paying Customers: {paying_customers_count:,} ({conversion_rate:.1f}% conversion rate)")
print(f"Average Revenue Per User (ARPU): ${df['in_game_purchase_usd'].mean():.2f}")
print(f"Average Revenue Per Paying User (ARPPU): ${df[df['is_paying_customer']]['in_game_purchase_usd'].mean():.2f}")

purchase_bins = [0, 10, 25, 50, 100]
df['purchase_category'] = pd.cut(df[df['is_paying_customer']]['in_game_purchase_usd'],
                                 bins=purchase_bins,
                                 labels=['Micro ($0-10)', 'Small ($10-25)', 
                                        'Medium ($25-50)', 'Large ($50+)'],
                                 include_lowest=True)

purchase_dist = df[df['is_paying_customer']]['purchase_category'].value_counts()
print("\nPurchase Amount Distribution (Paying Customers):")
for category, count in purchase_dist.items():
    percentage = (count / paying_customers_count) * 100
    print(f"  {category}: {count:,} ({percentage:.1f}%)")

# 6. PLATFORM ANALYSIS
print("\n6. PLATFORM ANALYSIS")
print("-"*80)

platform_stats = df.groupby('platform').agg({
    'player_id': 'count',
    'session_time_minutes': 'mean',
    'in_game_purchase_usd': 'mean',
    'is_paying_customer': 'mean'
}).round(2)

platform_stats.columns = ['Players', 'Avg_Session', 'Avg_Purchase', 'Conversion_Rate']
print(platform_stats.to_string())

# 7. KEY INSIGHTS
print("\n" + "="*80)
print("KEY INSIGHTS & RECOMMENDATIONS")
print("="*80)

insights = [
    f"1. ENGAGEMENT-PURCHASE LINK: Players with longer session times show {correlation:.2f} correlation with purchases",
    f"2. RETENTION CHALLENGE: {avg_retention.iloc[0] - avg_retention.iloc[-1]:.0f}% drop in retention from Week 1 to Week 13",
    f"3. REGIONAL OPPORTUNITY: {best_revenue_region} generates highest revenue, consider focused campaigns",
    f"4. CONVERSION RATE: {conversion_rate:.1f}% of players make purchases - benchmark against industry (5-20%)",
    f"5. ACTIVE PLAYER BASE: {df['is_active'].mean()*100:.1f}% of players active in last 7 days",
    f"6. PLATFORM PREFERENCE: {df['platform'].value_counts().index[0]} is most popular platform"
]

for insight in insights:
    print(f"\n{insight}")

print("\n" + "="*80)
print("Analysis complete! Data ready for Power BI visualization.")
print("="*80)

# Save analysis files
retention_df.to_csv('retention_analysis.csv', index=False)
regional_stats.to_csv('regional_analysis.csv')
level_stats.to_csv('level_analysis.csv')

print("\nExported analysis files:")
print("  - retention_analysis.csv")
print("  - regional_analysis.csv")
print("  - level_analysis.csv")