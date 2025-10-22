import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
NUM_PLAYERS = 5000
START_DATE = datetime(2025, 7, 1)
END_DATE = datetime(2025, 9, 30)

# Generate Player IDs
player_ids = [f"P{str(i).zfill(6)}" for i in range(1, NUM_PLAYERS + 1)]

# Define regions with realistic distribution
regions = np.random.choice(
    ['North America', 'Europe', 'Asia-Pacific', 'Latin America', 'Middle East'],
    size=NUM_PLAYERS,
    p=[0.35, 0.30, 0.20, 0.10, 0.05]
)

# Generate player levels (1-100) with realistic distribution
player_levels = np.random.choice(
    range(1, 101),
    size=NUM_PLAYERS,
    p=np.exp(-np.linspace(0, 5, 100)) / np.sum(np.exp(-np.linspace(0, 5, 100)))
)

# Generate session times (in minutes) - correlated with player level
base_session_time = np.random.gamma(shape=2, scale=30, size=NUM_PLAYERS)
level_bonus = player_levels * 0.5
session_time_minutes = np.clip(base_session_time + level_bonus + np.random.normal(0, 10, NUM_PLAYERS), 5, 300)

# Generate in-game purchases (correlation with session time)
purchase_probability = 0.4
makes_purchase = np.random.random(NUM_PLAYERS) < purchase_probability

purchase_amounts = np.zeros(NUM_PLAYERS)
for i in range(NUM_PLAYERS):
    if makes_purchase[i]:
        base_amount = session_time_minutes[i] * 0.08
        purchase_amounts[i] = np.clip(
            base_amount + np.random.gamma(2, 5),
            0.99,
            99.99
        )

# Generate days since last login
days_since_last_login = np.zeros(NUM_PLAYERS, dtype=int)
for i in range(NUM_PLAYERS):
    if session_time_minutes[i] > 60:
        days_since_last_login[i] = np.random.choice(range(0, 8), p=[0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.01, 0.01])
    elif session_time_minutes[i] > 30:
        days_since_last_login[i] = np.random.choice(range(0, 15))
    else:
        days_since_last_login[i] = np.random.choice(range(0, 31))

# Generate join dates
join_dates = [START_DATE + timedelta(days=np.random.randint(0, 90)) for _ in range(NUM_PLAYERS)]

# Generate last login dates
last_login_dates = [END_DATE - timedelta(days=int(days)) for days in days_since_last_login]

# Calculate total games played
total_games_played = (player_levels * 10 + session_time_minutes / 10 + np.random.normal(0, 50, NUM_PLAYERS)).astype(int)
total_games_played = np.clip(total_games_played, 10, 5000)

# Generate platform preference
platforms = np.random.choice(
    ['Xbox Series X|S', 'Xbox One', 'PC (Windows)', 'Cloud Gaming'],
    size=NUM_PLAYERS,
    p=[0.40, 0.25, 0.25, 0.10]
)

# Create DataFrame
df = pd.DataFrame({
    'player_id': player_ids,
    'region': regions,
    'player_level': player_levels,
    'session_time_minutes': np.round(session_time_minutes, 2),
    'in_game_purchase_usd': np.round(purchase_amounts, 2),
    'days_since_last_login': days_since_last_login,
    'join_date': join_dates,
    'last_login_date': last_login_dates,
    'total_games_played': total_games_played,
    'platform': platforms
})

# Add calculated fields
df['account_age_days'] = (END_DATE - df['join_date']).dt.days
df['is_active'] = df['days_since_last_login'] <= 7
df['is_paying_customer'] = df['in_game_purchase_usd'] > 0
df['engagement_score'] = (
    (df['session_time_minutes'] / 60) * 0.4 +
    (df['total_games_played'] / 100) * 0.3 +
    (7 - np.clip(df['days_since_last_login'], 0, 7)) * 0.3
).round(2)

# Reorder columns
df = df[[
    'player_id', 'region', 'platform', 'player_level', 
    'session_time_minutes', 'in_game_purchase_usd', 
    'days_since_last_login', 'is_active', 'is_paying_customer',
    'join_date', 'last_login_date', 'account_age_days',
    'total_games_played', 'engagement_score'
]]

# Save to CSV
df.to_csv('player_behavior.csv', index=False)

print(f"Dataset generated successfully!")
print(f"\nDataset Overview:")
print(f"Total Players: {len(df)}")
print(f"Date Range: {START_DATE.date()} to {END_DATE.date()}")
print(f"\nKey Statistics:")
print(f"Active Players (last 7 days): {df['is_active'].sum()} ({df['is_active'].mean()*100:.1f}%)")
print(f"Paying Customers: {df['is_paying_customer'].sum()} ({df['is_paying_customer'].mean()*100:.1f}%)")
print(f"Average Session Time: {df['session_time_minutes'].mean():.1f} minutes")
print(f"Total Revenue: ${df['in_game_purchase_usd'].sum():,.2f}")
print(f"Average Purchase (paying customers): ${df[df['is_paying_customer']]['in_game_purchase_usd'].mean():.2f}")
print(f"\nRegion Distribution:")
print(df['region'].value_counts())
print(f"\nPlatform Distribution:")
print(df['platform'].value_counts())
print(f"\nFirst 5 rows:")
print(df.head())