import sys
sys.path.insert(0, 'src')

from deep_learning.data_utils import load_acp_data

df = load_acp_data('balanced1')
print(f'Success! Shape: {df.shape}')
print(df.head())
