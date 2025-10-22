import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Mac compatibility
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_palette("husl")
plt.style.use('seaborn-v0_8-darkgrid')

# Load data
df = pd.read_csv('player_behavior.csv')
retention_df = pd.read_csv('retention_analysis.csv')

# Create figure
fig = plt.figure(figsize=(20, 12))

# VIS 1: Retention Line Chart
ax1 = plt.subplot(2, 3, 1)
avg_retention = retention_df.groupby('week')['retention_rate'].mean()
ax1.plot(avg_retention.index, avg_retention.values, 
         marker='o', linewidth=2.5, markersize=8, color='#0078D4')
ax1.fill_between(avg_retention.index, 0, avg_retention.values, alpha=0.3, color='#0078D4')
ax1.set_xlabel('Weeks Since Join', fontsize=12, fontweight='bold')
ax1.set_ylabel('Retention Rate (%)', fontsize=12, fontweight='bold')
ax1.set_title('Player Retention Rate Over 13 Weeks', fontsize=14, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 100)

ax1.annotate(f'Week 1: {avg_retention.iloc[0]:.1f}%', 
            xy=(1, avg_retention.iloc[0]), xytext=(2, avg_retention.iloc[0] + 10),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontsize=10, color='red')
ax1.annotate(f'Week 13: {avg_retention.iloc[-1]:.1f}%', 
            xy=(13, avg_retention.iloc[-1]), xytext=(11, avg_retention.iloc[-1] - 10),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontsize=10, color='red')

# VIS 2: Session Time by Region
ax2 = plt.subplot(2, 3, 2)
regional_session = df.groupby('region')['session_time_minutes'].mean().sort_values(ascending=False)
colors = sns.color_palette("viridis", len(regional_session))
bars = ax2.barh(regional_session.index, regional_session.values, color=colors)
ax2.set_xlabel('Average Session Time (minutes)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Region', fontsize=12, fontweight='bold')
ax2.set_title('Average Session Time by Region', fontsize=14, fontweight='bold', pad=20)

for i, (bar, value) in enumerate(zip(bars, regional_session.values)):
    ax2.text(value + 1, i, f'{value:.1f} min', va='center', fontsize=10, fontweight='bold')

# VIS 3: Purchase Distribution Pie
ax3 = plt.subplot(2, 3, 3)
paying_customers = df[df['is_paying_customer']]
purchase_bins = [0, 10, 25, 50, 100]
df['purchase_category'] = pd.cut(paying_customers['in_game_purchase_usd'],
                                 bins=purchase_bins,
                                 labels=['Micro\n($0-10)', 'Small\n($10-25)', 
                                        'Medium\n($25-50)', 'Large\n($50+)'],
                                 include_lowest=True)
purchase_dist = df[df['is_paying_customer']]['purchase_category'].value_counts()

colors_pie = ['#107C10', '#0078D4', '#FFB900', '#E81123']
wedges, texts, autotexts = ax3.pie(purchase_dist.values, 
                                    labels=purchase_dist.index,
                                    autopct='%1.1f%%',
                                    startangle=90,
                                    colors=colors_pie,
                                    explode=[0.05] * len(purchase_dist))

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

for text in texts:
    text.set_fontsize(11)
    text.set_fontweight('bold')

ax3.set_title('In-Game Purchase Distribution\n(Paying Customers)', 
              fontsize=14, fontweight='bold', pad=20)

# VIS 4: Engagement Box Plot
ax4 = plt.subplot(2, 3, 4)
df['level_tier'] = pd.cut(df['player_level'], 
                          bins=[0, 25, 50, 75, 100],
                          labels=['Beginner\n(1-25)', 'Intermediate\n(26-50)', 
                                 'Advanced\n(51-75)', 'Expert\n(76-100)'])

box_data = [df[df['level_tier'] == tier]['engagement_score'].values 
            for tier in df['level_tier'].cat.categories]

bp = ax4.boxplot(box_data, labels=df['level_tier'].cat.categories,
                 patch_artist=True, showmeans=True)

colors_box = ['#E3F2FD', '#90CAF9', '#42A5F5', '#1976D2']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)

ax4.set_ylabel('Engagement Score', fontsize=12, fontweight='bold')
ax4.set_xlabel('Player Level Tier', fontsize=12, fontweight='bold')
ax4.set_title('Engagement Score Distribution by Player Level', 
              fontsize=14, fontweight='bold', pad=20)
ax4.grid(True, alpha=0.3, axis='y')

# VIS 5: Revenue by Region
ax5 = plt.subplot(2, 3, 5)
regional_revenue = df.groupby(['region', 'is_paying_customer'])['in_game_purchase_usd'].sum().unstack(fill_value=0)
regional_revenue_sorted = regional_revenue.sum(axis=1).sort_values(ascending=False)
regional_revenue = regional_revenue.loc[regional_revenue_sorted.index]

regional_revenue.plot(kind='bar', stacked=False, ax=ax5, 
                     color=['#D3D3D3', '#107C10'], width=0.7)
ax5.set_xlabel('Region', fontsize=12, fontweight='bold')
ax5.set_ylabel('Total Revenue ($)', fontsize=12, fontweight='bold')
ax5.set_title('Revenue by Region', fontsize=14, fontweight='bold', pad=20)
ax5.legend(['Non-Paying', 'Paying'], title='Customer Type', fontsize=10)
ax5.set_xticklabels(ax5.get_xticklabels(), rotation=45, ha='right')
ax5.grid(True, alpha=0.3, axis='y')
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# VIS 6: Platform Activity
ax6 = plt.subplot(2, 3, 6)
platform_activity = df.groupby(['platform', 'is_active']).size().unstack(fill_value=0)
platform_activity.plot(kind='bar', ax=ax6, color=['#E74856', '#10893E'], width=0.7)
ax6.set_xlabel('Platform', fontsize=12, fontweight='bold')
ax6.set_ylabel('Number of Players', fontsize=12, fontweight='bold')
ax6.set_title('Active vs Inactive Players by Platform', fontsize=14, fontweight='bold', pad=20)
ax6.legend(['Inactive (>7 days)', 'Active (≤7 days)'], fontsize=10)
ax6.set_xticklabels(ax6.get_xticklabels(), rotation=45, ha='right')
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout(pad=3.0)
plt.savefig('player_behavior_dashboard_preview.png', dpi=300, bbox_inches='tight')
print("Dashboard preview saved as 'player_behavior_dashboard_preview.png'")
print("\nVisualization Summary:")
print("1. Line Chart: Retention trends over 13 weeks")
print("2. Horizontal Bar: Regional session time comparison")
print("3. Pie Chart: Purchase amount distribution")
print("4. Box Plot: Engagement by player level")
print("5. Bar Chart: Revenue by region")
print("6. Grouped Bar: Platform activity status")

plt.show()