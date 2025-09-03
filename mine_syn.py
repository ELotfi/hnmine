from datasets import load_dataset, Dataset
import os, json, torch
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import random 
from tqdm import tqdm



sampling_methods = {
	"perc-topk": {"conf":{"perc":.98, "k":20, "kk":7, "include_top1":True}},
	"std-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True}},
	"avgstd-topk": {"conf":{"coef":1.0, "k":20, "kk":7, "include_top1":True}}
}

def sample_negatives(train_df, method):
	if method == 'perc-topk':
		config = sampling_methods[method]
		
		def sample_by_perc_topk(row):
			pos_scores, negs = row['pos_scores'], row['negs']
			threshold = min([config['perc']*s for s in pos_scores])
			selected_negs = [n['corpus-id'] for n in negs if n['score']<=threshold][:config['k']]
			sampled_negs = 	selected_negs[0] if config['include_top1'] else []
			sampled_negs = sampled_negs + random.sample(selected_negs[int(config['include_top1']):], (config['kk'] - int(config['include_top1'])))
			return selected_negs
		
		train_df['perc-topk-negs'] = train_df.apply(sample_by_perc_topk, axis=1)
		return train_df




def add_negatives(topks, corpus_df:pd.DataFrame, train_df:pd.DataFrame, sampling_method=None):
	train_df['idx'] = range(len(train_df))
	corpus_df_idx = corpus_df.reset_index()

	def add_negs(row):
		row_negs = topks[row.idx]
		row_negs = [{'corpus_id':corpus_df_idx.loc[n['corpus_id'], '_id'], 'score':n['score']} for n in row_negs]
		row_negs = [n for n in row_negs if n['corpus_id'] != row['pos-id']]
		return row_negs

	train_df['negs'] = train_df.apply(add_negs, axis=1)
	if sampling_method != None: train_df = sample_negatives(train_df, sampling_method)
	return train_df




def build_neg_dataset(hn_model, dataset:Dataset, corpus:Dataset, doc_embeddings, args):
	corpus_df = corpus.to_pandas().set_index('_id')
	dataset_df = dataset.to_pandas()

	train_queries = [f'Instruct: {dataset[i]["task_desc"]}\nQuery: {dataset[i]["query"]}' for i in range(len(dataset))]
	#docs = corpus['text']
	positives, negatives = dataset['pos'], dataset['neg']

	train_q_embeddings = hn_model.encode(train_queries, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	#doc_embeddings = hn_model.encode(docs, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	pos_embeddings = hn_model.encode(positives, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	neg_embeddings = hn_model.encode(negatives, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	
	pos_scores = util.pairwise_cos_sim(train_q_embeddings, pos_embeddings)
	neg_scores = util.pairwise_cos_sim(train_q_embeddings, neg_embeddings)
	
	print('Search ...')
	topks = util.semantic_search(train_q_embeddings, doc_embeddings, top_k= args.k)
	print('Getting pos/neg scores ...')
	dataset = dataset.add_column(name = 'pos_scores', column = [[s] for s in pos_scores.tolist()])
	dataset = dataset.add_column(name = 'neg_scores', column = [[s] for s in neg_scores.tolist()])

	#json.dump(negs, open(f'{dataset_id}-{args.k}-negs-e5li.json','w'))
	print('Removing pos ...')
	dataset_df = add_negatives(topks, corpus_df, dataset_df)

	dataset_df = dataset_df.set_index('idx') #, sampling_method='perc-topk')
	#columns = ["query-id", "pos-ids", "score", "query", "pos_scores", "negs", "idx"]
	dataset_df = Dataset.from_pandas(dataset_df)
	
	return dataset_df





hfid = 'Ehsanl/SynRet_v3'
DATASETS = ['ss', 'sl', 'ls', 'sts', 'll']

def main(args):
	print('Building the datasets ...')
	hn_model = SentenceTransformer('intfloat/multilingual-e5-large-instruct', model_kwargs={'torch_dtype': torch.float16})
	corpus = load_dataset(hfid, data_dir='corpus', split='train')
	triplets = load_dataset(hfid, data_dir='triplets', split='train').rename_columns({'pos_scores':'rr_pos_score', 'neg_scores':'rr_neg_score'})
	short_corpus = corpus.filter(lambda x: x['type']=='short')
	long_corpus = corpus.filter(lambda x: x['type']=='long')
	label_corpus = corpus.filter(lambda x: x['type']=='label')
	
	long_embeddings = hn_model.encode(long_corpus['text'], normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	short_embeddings = hn_model.encode(short_corpus['text'], normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	label_embeddings = hn_model.encode(label_corpus['text'], normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	
	corpus_ids = {'sl':long_corpus, 'ls':label_corpus, 'sts':short_corpus, 'ss':short_corpus, 'll':long_corpus}
	corpus_embds = {'sl':long_embeddings, 'ls':label_embeddings, 'sts':short_embeddings, 'ss':short_embeddings, 'll':long_embeddings}
	

	for dataset_id in DATASETS:
		print(f'Creating {dataset_id} ...')
		dataset = triplets.filter(lambda x: x['task_type']==dataset_id)
		processed_dataset = build_neg_dataset(hn_model, dataset, corpus_ids[dataset_id], corpus_embds[dataset_id], args)
		processed_dataset.to_json(f'/home/ubuntu/projects/RetData/data/{dataset_id}-{args.k}negs_me5li.jsonl')
		#processed_dataset.push_to_hub(args.repo_id, config_name=dataset_id)









if __name__ == '__main__':
	parser = ArgumentParser()
	parser.add_argument('--k', default=200)
	parser.add_argument('--repo_id', default='Ehsanl/RetNLneg')
	args = parser.parse_args()
	main(args)
