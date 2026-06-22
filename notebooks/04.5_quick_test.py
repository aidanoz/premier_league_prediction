import requests
import re

url = "https://understat.com/league/EPL/2020"
response = requests.get(url)

# Print a chunk of the page to see the structure
print(response.text[5000:8000])