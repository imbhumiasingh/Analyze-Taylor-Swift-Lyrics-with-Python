#!/usr/bin/env python
# coding: utf-8

# # Analyze Taylor Swift Lyrics with Python

# # Section1 : Importing libraries & Load dataset

# In[1]:


# 1. Importing Libraries

import pandas as pd
import numpy as np
import re
import string

import seaborn as sns
import matplotlib.pyplot as plt

import collections
import nltk

from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction import text

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('vader_lexicon')


# In[2]:


# 2. Load Dataset
lyrics = pd.read_csv('taylor_swift_lyrics.csv', encoding='latin1')


# In[3]:


# Display first 5 rows
lyrics.head()


# In[4]:


# 3. Understand the Data

# Dataset Dimensions
print("Dataset shape:", lyrics.shape)

# Dataset information
lyrics.info()

# Check missing values
lyrics.isnull().sum()

# Check unique years
print("Years: ", lyrics['year'].unique())

# Check unique albums
print("Number of albums: ", lyrics['album'].nunique())


# # Section 2. Clean the lyric text

# In[5]:


# 4. Convert lyrics into lowercase
lyrics['clean_lyric'] = lyrics['lyric'].str.lower()


# In[6]:


# 5. Remove punctuation¶
lyrics['clean_lyric'] = lyrics['clean_lyric'].apply(lambda x: ''.join(char for char in x if char not in string.punctuation))


# In[7]:


# 6. Understand stopwords

skl_stop = text.ENGLISH_STOP_WORDS
print(skl_stop)


# In[8]:


# 7. Inspect cleaned lyrics
lyrics[['lyric', 'clean_lyric']].head(10)


# # Section 3. Find midnight mentions

# In[9]:


# 8. Search for midnight
lyrics['midnight'] = lyrics['clean_lyric'].str.contains(r'\bmidnight\b', na=False)

# 9. Count midnight mentions 
midnight_count = lyrics['midnight'].sum()
print("Total midnight mentions:", midnight_count)


# In[10]:


lyrics.columns


# In[11]:


# 10. Inspect the lyrics containing midnight
midnight_lyrics = lyrics.loc[lyrics['midnight'], ['album', 'track_title', 'year', 'lyric']]
midnight_lyrics


# # Section 4. Expand the keyword list

# In[12]:


# Midnight might not be the only way that Taylor Swift has talked about night. We need to expand our list. 
# night, day, and other time-related words
# 11. Create keyword categories
night = ['night','midnight', 'dawn', 'dusk', 'evening', 'late', 'dark', '1am', '2am', '3am', '4am']
day = ['day', 'morning', 'light', 'sun', 'dawn', 'noon', 'golden', 'bright']
time = ['today', 'tomorrow', 'yesterday']


# In[13]:


# 12. Create a regular expression string for each list of words
night_regex = '|'.join(night)
day_regex = '|'.join(day)
time_regex = '|'.join(time)


# In[14]:


print(night_regex)
print(day_regex)
print(time_regex)


# In[15]:


# 13. Identify keyword mentions & creating a new column for each category
lyrics['night'] = lyrics['clean_lyric'].str.contains(night_regex, na=False)
# print(lyrics['night'])
lyrics['day'] = lyrics['clean_lyric'].str.contains(day_regex, na=False)
lyrics['time'] = lyrics['clean_lyric'].str.contains(time_regex, na=False)


# In[16]:


# 14. Count the number of lyrics containing each category
night_count = sum(lyrics['night'])
day_count = lyrics['day'].sum()
time_count = lyrics['time'].sum()


# In[17]:


# Print the counts
print("Night mentions:", night_count)
print("Day mentions:", day_count)
print("Time mentions:", time_count)


# In[18]:


# 15. Inspect the first few rows
lyrics[['clean_lyric', 'night', 'day', 'time']]


# # Section 5. Visualize how Taylor Swift's mentions of time have changed over time. 

# In[19]:


# 16. create a new dataframe for yearly mentions that groups mentions by year
yearly_mentions = lyrics.groupby('year')[['night', 'day', 'time']].sum().reset_index()
yearly_mentions.head()


# In[20]:


# 17. Plot the mentions of night over years
plt.figure(figsize = (10,5))
plt.plot(yearly_mentions['year'], yearly_mentions['night'])
plt.xlabel('Year')
plt.ylabel('Number of night mentions')
plt.title('Taylor Swift Night mentions over time')
plt.xticks(yearly_mentions['year'])
plt.grid(alpha=0.3)
plt.show()


# In[21]:


# 18. Plot the mentions of day over years
plt.figure(figsize = (10,5))
plt.plot(yearly_mentions['year'], yearly_mentions['day'])
plt.xlabel('Year')
plt.ylabel('Number of day mentions')
plt.title('Taylor Swift Day mentions over time')
plt.xticks(yearly_mentions['year'])
plt.grid(alpha=0.3)
plt.show()


# In[22]:


# 19. Plot the mentions of time over years
plt.figure(figsize = (10,5))
plt.plot(yearly_mentions['year'], yearly_mentions['time'])
plt.xlabel('Year')
plt.ylabel('Number of time mentions')
plt.title('Taylor Swift Time mentions over time')
plt.xticks(yearly_mentions['year'])
plt.grid(alpha=0.3)
plt.show()


# In[23]:


# 20. Compare day and night mentions 
yearly_mentions.plot(x = 'year', y = ['night','day'], kind = 'bar',figsize = (12,6))

plt.xlabel('Year')
plt.ylabel('Number of Mentions')
plt.title('Comparison of number of mentions over time')

plt.xticks(rotation=0)
plt.legend(title='Category')
plt.show()


# In[24]:


lyrics['year'].unique()


# # Section 6: Sentiment analysis using VADER

# In[25]:


# 21. Download the VADER lexicon
nltk.download('vader_lexicon')


# In[26]:


# 22. Initialize the sentiment analyzer
sia = SentimentIntensityAnalyzer()


# In[27]:


# 23. Understand sentiment analysis
# Before applying it to the complete dataset, let's test it on a few sentences.
sia.polarity_scores("I am extremely happy and excited today!")


# In[28]:


# 24. Apply sentiment analysis to lyrics
lyrics['Sentiment'] = lyrics['lyric'].apply(lambda x: sia.polarity_scores(x))


# In[29]:


# 25. Extract individual sentiment scores
lyrics['neg'] = lyrics['Sentiment'].apply(lambda x: x['neg'])
lyrics['neu'] = lyrics['Sentiment'].apply(lambda x: x['neu'])
lyrics['pos'] = lyrics['Sentiment'].apply(lambda x: x['pos'])
lyrics['compound'] = lyrics['Sentiment'].apply(lambda x: x['compound'])


# In[30]:


# 26. Inspect sentiment results
lyrics[['lyric', 'neg', 'neu', 'pos', 'compound']].head(10)


# In[31]:


# 27. Classify lyrics according to sentiment
# We'll use the commonly used VADER compound score thresholds.
def sentiment_category(score):
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'
    
# Applying the function
lyrics['sentiment_category'] = lyrics['compound'].apply(sentiment_category)

# Inspect the results:
lyrics[['lyric', 'compound', 'sentiment_category']].head(10)


# In[32]:


# 28. Count positive, negative and neutral lyrics
sentiment_counts = lyrics['sentiment_category'].value_counts()
print(sentiment_counts)


# In[33]:


# Visualize the distribution:
plt.figure(figsize=(8,5))

sns.countplot(
    data = lyrics,
    x = 'sentiment_category',
    order = ['Positive', 'Neutral', 'Negative'])

plt.xlabel('Sentiment Category')
plt.ylabel('Number of lyrics lines')
plt.title('Distribution of Sentiment in Taylor Swift lyrics')

plt.show()


# # Section 7: Analyze sentiment over Taylor Swift's career

# In[34]:


# 29. Calculate yearly average sentiment
yearly_sentiment = lyrics.groupby('year')[['neg', 'neu', 'pos', 'compound']].mean().reset_index()
yearly_sentiment


# In[35]:


# 30. Plot average compound sentiment over time
plt.figure(figsize=(10,5))

plt.plot(
    yearly_sentiment['year'],
    yearly_sentiment['compound'],
    marker = 'o')

plt.axhline(y=0, linestyle='--', alpha=0.5)

plt.xlabel('Year')
plt.ylabel('Average Compound Sentiment')
plt.title('Average Sentiment of Taylor Swift Lyrics Over Time')

plt.xticks(yearly_sentiment['year'])
plt.grid(alpha=0.3)

plt.show()


# In[36]:


# 31. Compare positive and negative sentiment over time
plt.figure(figsize=(10,5))

plt.plot(
    yearly_sentiment['year'],
    yearly_sentiment['pos'],
    marker='o',
    label='Positive')

plt.plot(
    yearly_sentiment['year'],
    yearly_sentiment['neg'],
    marker='o',
    label='Negative')

plt.xlabel = 'Year'
plt.ylabel = 'Average Sentiment Score'
plt.title('Positive vs Negative Sentiment Over Time')

plt.xticks(yearly_sentiment['year'])
plt.legend()
plt.grid(alpha=0.3)

plt.show()


# # Section 8: Compare sentiment towards day and night

# In[37]:


# 32. Separate day and night lyrics
day_lyrics = lyrics[lyrics['day'] == True].copy()
night_lyrics = lyrics[lyrics['night'] == True].copy()


# In[38]:


print("Day-related lyric lines:", len(day_lyrics))
print("Night-related lyric lines:", len(night_lyrics))


# In[39]:


# 33. Calculate average sentiment scores
day_sentiment = day_lyrics[['neg', 'neu', 'pos', 'compound']].mean()
night_sentiment = night_lyrics[['neg', 'neu', 'pos', 'compound']].mean()


# In[40]:


sentiment_comparison = pd.DataFrame({
    'Day': day_sentiment,
    'Night': night_sentiment
})
sentiment_comparison


# In[46]:


# 34. Compare average compound sentiment
print("Average Day Sentiment:", day_sentiment['compound'])

print("Average Night Sentiment:", night_sentiment['compound'])


# In[47]:


if day_sentiment['compound'] > night_sentiment['compound']:

    print("Taylor Swift expresses more positive sentiment towards DAY.")

elif night_sentiment['compound'] > day_sentiment['compound']:

    print("Taylor Swift expresses more positive sentiment towards NIGHT.")

else:

    print("Both categories have equal average sentiment.")


# In[48]:


import importlib
import matplotlib
import matplotlib.pyplot as plt

importlib.reload(matplotlib.pyplot)

plt = matplotlib.pyplot


# In[49]:


# 35. Visualize day vs night sentiment
sentiment_comparison.plot(
    kind='bar',
    figsize=(10, 6)
)

plt.xlabel('Sentiment Scores')
plt.ylabel('Average Score')
plt.title('Sentiment Comparison: Day vs Night')

plt.xticks(rotation=0)
plt.legend(title='Category')

plt.show()


# In[50]:


# 36. Compare positive and negative sentiment
sentiment_comparison.loc[['pos', 'neg']].plot(kind = 'bar', figsize = (8,5))

plt.xlabel('Sentiment type')
plt.ylabel('Average Score')
plt.title('Positive and Negative Sentiment: Day vs Night')

plt.xticks(rotation=0)
plt.legend(title='Category')

plt.show()


# In[52]:


# 37. Compare sentiment distributions
comparison_data = pd.concat([day_lyrics.assign(category='Day'), night_lyrics.assign(category='Night')])

plt.figure(figsize=(9,5))

sns.boxplot(data = comparison_data, x = 'category', y = 'compound')
plt.xlabel('Category')
plt.ylabel('Compound Sentiment')
plt.title('Distribution of Sentiment: Day vs Night')

plt.show()


# In[53]:


# 38. Generate a final comparison table
final_comparison = pd.DataFrame({
    'Category': ['Day', 'Night'],

    'Total_Lines': [
        len(day_lyrics),
        len(night_lyrics)
    ],

    'Positive_Sentiment': [
        day_sentiment['pos'],
        night_sentiment['pos']
    ],

    'Negative_Sentiment': [
        day_sentiment['neg'],
        night_sentiment['neg']
    ],

    'Compound_Sentiment': [
        day_sentiment['compound'],
        night_sentiment['compound']
    ]
})

final_comparison


# In[55]:


# 39. Print the final findings
print("========== FINAL PROJECT FINDINGS ==========")

print("\nKeyword Mentions")

print("Midnight:", lyrics['midnight'].sum())
print("Night:", lyrics['night'].sum())
print("Day:", lyrics['day'].sum())
print("Time:", lyrics['time'].sum())

print("\nOverall Sentiment")

print(lyrics['sentiment_category'].value_counts())

print("\nYearly Average Sentiment")

print(yearly_sentiment)

print("\nDay vs Night Sentiment")

print(final_comparison)

print("\n============================================")

