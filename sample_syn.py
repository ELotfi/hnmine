from datasets import load_dataset, Dataset
import os, json, torch
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import random 
from tqdm import tqdm
from statistics import stdev



sampling_methods = {
	"perc-topk": {"conf":{"perc":.98, "k":20, "kk":7, "include_top1":True, "include_orign":True}},
	"std-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True, "include_orign":True}},
	"avgstd-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True, "include_orign":True}}
}



TOKEN = ''




def get_threshold(row, method, dataset_id):
	#pos_scores = row['pos_scores']
	config = sampling_methods[method]['conf']
	if method=='perc-topk': 
		threshold = config['perc']*row['pos_scores'][0]
	elif method == 'std-topk': 
		std = stdev([row['pos_scores'][0]] + [n['score'] for n in row['negs']])
		threshold = (row['pos_scores'][0] - config['coef']*std)
	elif method == 'avgstd-topk': 
		std = DATASETS[dataset_id]['std']
		threshold = (row['pos_scores'][0] - config['coef']*std)
	return threshold



def sample_negatives(train_df, method, dataset_id, warnings):
	config = sampling_methods[method]['conf']
		
	def sample_by_sim(row):
		row['orig_neg_score'] = row['neg_scores'][0]
		negs = row['negs']
		threshold = get_threshold(row, method, dataset_id)
		#low_upper_theshold, hi_upper_theshold = min(row['pos_scores']), max(row['pos_scores'])
		upper_threshold = row['pos_scores'][0]
		selected_negs = [n for n in negs if n['score'] <= threshold][:config['k']]
		top_neg = [{'corpus_id':row['neg-id'], 'score':row['orig_neg_score']}] if config["include_orign"] else []
		top_neg += (selected_negs[:1] if (config['include_top1'] and len(selected_negs)>0) else [])
		num_samples = (config['kk'] - len(top_neg))
		if num_samples <= len(selected_negs[len(top_neg):]):
			sampled_negs = top_neg + random.sample(selected_negs[len(top_neg):], k=num_samples)
			warnings.write('Code 0 \n')
		elif len(selected_negs[len(top_neg):]) > 0:
			sampled_negs = top_neg + random.choices(selected_negs[len(top_neg):], k=num_samples)
			warnings.write('Code 1 \n')
		else:
			default_pool = [n for n in negs if n['score'] <= upper_threshold]
			if len(default_pool) >= num_samples:
				sampled_negs = top_neg + random.sample(default_pool, num_samples)
				warnings.write('Code 2 \n')
			else:
				sampled_negs =[]
				warnings.write('Code 5 \n')
		#row[f'{args.sample_method}-negs'] = sampled_negs
		row[f'{args.sample_method}-negs'] = [n['corpus_id'] for n in sampled_negs] if sampled_negs !=[] else None
		row['neg_scores'] = [n['score'] for n in sampled_negs] if sampled_negs !=[] else None
		return row
	
	print('Sampling negatives ...')
	print(f'Initial size: {len(train_df)}')	
	train_df = train_df.progress_apply(sample_by_sim, axis=1).dropna()
	print(f'Final size: {len(train_df)}')	
	return train_df


#columns = ["query-id", "pos-ids", "score", "query", "pos_scores", "negs", "idx"]
def build_dataset(corpus, dataset_id, args):
	warnings = open(f'{dataset_id}_warnings.txt', 'w')
	train_set = load_dataset(hfid, data_dir = f'{dataset_id}_neg2', split='train') #['train']
	train_df = train_set.to_pandas().set_index('idx') #.explode(['pos-ids','pos_scores'])
	train_df = sample_negatives(train_df, args.sample_method, dataset_id, warnings)

	corpus_df = corpus.to_pandas().set_index('_id')
	neg_colmn = f'{args.sample_method}-negs'

	def add_text(row):
		row['pos'] = corpus_df.loc[row['pos-id'], 'text']
		row['neg'] = [corpus_df.loc[cid, 'text'] for cid in row[neg_colmn]]
		return row
	
	print('Adding text ...')
	train_df = train_df.progress_apply(add_text, axis=1).drop(["query-id", "pos-id", 'neg-id', "negs"] ,axis=1)
	train_set = Dataset.from_pandas(train_df)
	return train_set



hfid = 'Ehsanl/SynRet_v3'
DATASETS = ['ss', 'sl', 'ls', 'sts', 'll']

tqdm.pandas()
def main(args):
	corpus = load_dataset(hfid, data_dir='corpus', split='train')
	print('Building the datasets ...')
	for dataset_id in DATASETS[1:]:
		print(f'Building {dataset_id} ...')
		processed_dataset = build_dataset(corpus, dataset_id, args)
		processed_dataset.to_json(f'/home/ubuntu/projects/RetData/data/{dataset_id}-mined.jsonl')
		#processed_dataset.push_to_hub(args.repo_id, config_name=dataset_id, token = TOKEN)





if __name__ == '__main__':
	parser = ArgumentParser()
	parser.add_argument('--repo_id', default='Ehsanl/SynEmbMinedkd')
	parser.add_argument('--sample_method', default='std-topk')
	args = parser.parse_args()
	main(args)
