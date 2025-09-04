from datasets import load_dataset, Dataset
import os, json, torch
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import random 
from tqdm import tqdm
from statistics import stdev

DATASETS = {
	"HotpotQA-NL": {"sources":"clips/beir-nl-hotpotqa", "negs":("Ehsanl/RetNLneg", 'hpqa'), 'std':0.008456960363358083},
	"FEVER-NL": {"sources":"clips/beir-nl-fever", "negs":("Ehsanl/RetNLneg", 'fevr'), 'std': 0.011890034354203058},
	"MSMARCO-NL": {"sources":"unicamp-dl/mmarco","negs":("Ehsanl/RetNLneg", 'mrco'), 'std': 0.009505063127613903},
	"SQuAD-NL": {"hf":"GroNLP/squad-nl-v2.0", "prompt": "Retrieve Wikipedia passages that answer the question."},
	"Quora-NL": {"hf":"clips/beir-nl-quora", "prompt":"Given a question, retrieve questions that are semantically equivalent to the given question."},
	"FiQA-NL": {"hf": "clips/beir-nl-fiqa", "prompt": "Given a financial question, retrieve user replies that best answer the question."}
}


sampling_methods = {
	"perc-topk": {"conf":{"perc":.98, "k":20, "kk":7, "include_top1":True}},
	"std-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True}},
	"avgstd-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True}}
}



TOKEN = ''


def get_corpus(dataset_id):
	hf_id = DATASETS[dataset_id]['sources']
	
	if dataset_id == 'MSMARCO-NL':
		corpus = load_dataset('unicamp-dl/mmarco', 'collection-dutch', trust_remote_code=True)['collection'].rename_column('id','_id')
	
	elif dataset_id == 'SQuAD-NL':	
		squad_nl = load_dataset(dataset_id, split='train').filter(lambda x: x['score']>0)
		docs = []
		for d in squad_nl['context']: 
			if d not in docs: docs.append(d)
		corpus = {f'corpus_{i}':j for i,j in enumerate(docs)}
	
	elif dataset_id == 'Quora-NL':	
		quors_nl = load_dataset(dataset_id, split='train') #.select(range(500))
		docs = []
		for d in quors_nl['sentence_2']: 
			if d not in docs: docs.append(d)
		corpus = {f'corpus_{i}':j for i,j in enumerate(docs)}
	
	else:
		corpus = load_dataset(hf_id, 'corpus')['corpus']
	return corpus #, corpus_rev




def get_threshold(row, method, dataset_id):
	#pos_scores = row['pos_scores']
	config = sampling_methods[method]['conf']
	if method=='perc-topk': 
		#threshold = min([config['perc']*s for s in pos_scores])
		threshold = config['perc']*row['pos_scores']
	elif method == 'std-topk': 
		#std = DATASETS[dataset_id]['std']
		std = stdev([row['pos_scores']] + [n['score'] for n in row['negs']])
		#threshold = min([(s - config['coef']*std) for s in pos_scores])
		threshold = (row['pos_scores'] - config['coef']*std)
	elif method == 'avgstd-topk': 
		std = DATASETS[dataset_id]['std']
		#std = stdev(list(row['pos_scores']) + [n['score'] for n in row['negs']])
		#threshold = min([(s - config['coef']*std) for s in pos_scores])
		threshold = (row['pos_scores'] - config['coef']*std)
	return threshold



def sample_negatives(train_df, method, dataset_id, warnings):
	config = sampling_methods[method]['conf']
		
	def sample_by_sim(row):
		negs = row['negs']
		threshold = get_threshold(row, method, dataset_id)
		#low_upper_theshold, hi_upper_theshold = min(row['pos_scores']), max(row['pos_scores'])
		upper_threshold = row['pos_scores']
		selected_negs = [n for n in negs if n['score'] <= threshold][:config['k']]
		top_neg = 	selected_negs[:1] if (config['include_top1'] and len(selected_negs)>0) else []
		num_samples = (config['kk'] - len(top_neg))
		if num_samples <= len(selected_negs[len(top_neg):]):
			sampled_negs = top_neg + random.sample(selected_negs[len(top_neg):], k=num_samples)
			warnings.write('Code 0 \n')
		elif len(selected_negs[len(top_neg):]) > 0:
			sampled_negs = top_neg + random.choices(selected_negs[len(top_neg):], k=num_samples)
			warnings.write('Code 1 \n')
		else:
			#lower_pool = [n['corpus_id'] for n in negs if n['score'] <= low_upper_theshold]
			#higher_pool = [n['corpus_id'] for n in negs if n['score'] <= hi_upper_theshold]
			default_pool = [n for n in negs if n['score'] <= upper_threshold]
			if len(default_pool) >= num_samples:
				sampled_negs = random.sample(default_pool, num_samples)
				warnings.write('Code 2 \n')
			# elif len(higher_pool) >= num_samples:
			# 	sampled_negs = random.sample(higher_pool, num_samples)
			# 	warnings.write('Code 3 \n')
			else:
				sampled_negs = random.sample([n for n in negs][50:], num_samples)
				warnings.write('Code 5 \n')
		#row[f'{args.sample_method}-negs'] = sampled_negs
		row[f'{args.sample_method}-negs'] = [n['corpus_id'] for n in sampled_negs]
		row['neg_scores'] = [n['score'] for n in sampled_negs]
		return row
	
	print('Sampling negatives ...')	
	train_df = train_df.progress_apply(sample_by_sim, axis=1)
	return train_df


#columns = ["query-id", "pos-ids", "score", "query", "pos_scores", "negs", "idx"]
def build_dataset(dataset_id, args):
	warnings = open(f'{dataset_id}_warnings.txt', 'w')
	negs = DATASETS[dataset_id]['negs']
	corpus = get_corpus(dataset_id)
	train_set = load_dataset(*negs)['train']
	#train_set = train_set.add_column(name='pos-id', column=train_set['pos-ids'])
	train_df = train_set.to_pandas().set_index('idx').explode(['pos-ids','pos_scores'])
	train_df = sample_negatives(train_df, args.sample_method, dataset_id, warnings)
	corpus_df = corpus.to_pandas().set_index('_id')
	has_title = 'title' in corpus_df.columns
	passage_content = ['title', 'text'] if has_title else ['text']
	neg_colmn = f'{args.sample_method}-negs'

	def add_text(row):
		row['pos'] = ['\n'.join(corpus_df.loc[row['pos-ids']][passage_content].tolist()).strip()]
		row['neg'] = ['\n'.join(corpus_df.loc[cid][passage_content].tolist()).strip() for cid in row[neg_colmn]]
		row['pos_scores'] = [row['pos_scores']]
		return row
	
	print('Adding text ...')
	train_df = train_df.progress_apply(add_text, axis=1).drop(["query-id", "pos-ids", "score", "negs"] ,axis=1)
	train_set = Dataset.from_pandas(train_df)
	return train_set




ALL_DATASETS = ['HotpotQA-NL','FEVER-NL','MSMARCO-NL', 'FiQA-NL', 'SQuAD-NL', 'Quora-NL',  'QA3-NL', 'ULTRA-NL']
config_ids = {'FEVER-NL':'fevr','HotpotQA-NL':'hpqa', 'SQuAD-NL':'squd', 'Quora-NL':'qura', 'MSMARCO-NL':'mrco'}

tqdm.pandas()
def main(args):
	print('Building the datasets ...')
	for dataset_id in ALL_DATASETS[:3]:
		print(f'Building {dataset_id} ...')
		processed_dataset = build_dataset(dataset_id, args)
		#processed_dataset.to_json(f'{dataset_id}-mined.jsonl')
		processed_dataset.push_to_hub(args.repo_id, config_name=config_ids[dataset_id], token = TOKEN)





if __name__ == '__main__':
	parser = ArgumentParser()
	parser.add_argument('--repo_id', default='Ehsanl/RetNLMinedkd')
	parser.add_argument('--sample_method', default='std-topk')
	args = parser.parse_args()
	main(args)
