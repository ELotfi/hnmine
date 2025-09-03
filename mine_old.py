from datasets import load_dataset, Dataset
import os, json, torch
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import random 
from tqdm import tqdm


DATASETS = {
	"HotpotQA-NL": {"hf":"clips/beir-nl-hotpotqa", "prompt":"Given a multi-hop question, retrieve documents that can help answer the question."},
	"FEVER-NL": {"hf":"clips/beir-nl-fever", "prompt":"Given a claim, retrieve documents that support or refute the claim"},
	"MSMARCO-NL": {"hf":"unicamp-dl/mmarco","prompt":"Given a web search query, retrieve relevant passages that answer the query."},
	"SQuAD-NL": {"hf":"GroNLP/squad-nl-v2.0", "prompt": "Retrieve Wikipedia passages that answer the question."},
	"Quora-NL": {"hf":"clips/beir-nl-quora", "prompt":"Given a question, retrieve questions that are semantically equivalent to the given question."},
	"FiQA-NL": {"hf": "clips/beir-nl-fiqa", "prompt": "Given a financial question, retrieve user replies that best answer the question."}
}

"""
MS-MARCO : Gegeven een webzoekopdracht, relevante passages ophalen die de zoekopdracht beantwoorden.
HotpotQA : Gegeven een multi-hopvraag, documenten ophalen die kunnen helpen de vraag te beantwoorden.
FEVER : Gegeven een bewering, documenten ophalen die de bewering ondersteunen of weerleggen
"""


sampling_methods = {
	"perc-topk": {"conf":{"perc":.95, "k":20, "kk":7, "include_top1":True}}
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



def add_instruct(query: str, task_description: str = None) -> str:
	if task_description == None: task_description = 'Given a search query, retrieve relevant passages that answer the query'
	return f'Instruct: {task_description}\nQuery: {query}'





def get_corpus(dataset_id):
	hf_id = DATASETS[dataset_id]['hf']
	
	if dataset_id == 'MSMARCO-NL':
		corpus = load_dataset('unicamp-dl/mmarco', 'collection-dutch')['collection'].rename_column('id','_id')
	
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






def add_negatives(negs, corpus_df:pd.DataFrame, train_df:pd.DataFrame, sampling_method=None):
	train_df['idx'] = range(len(train_df))
	corpus_df_idx = corpus_df.reset_index()

	def add_negs(row):
		row_negs = negs[row.idx]
		row_negs = [{'corpus_id':corpus_df_idx.loc[n['corpus_id'], '_id'], 'score':n['score']} for n in row_negs]
		row_negs = [n for n in row_negs if n['corpus_id'] not in row['corpus-id']]
		return row_negs

	train_df['negs'] = train_df.apply(add_negs, axis=1)
	if sampling_method != None: train_df = sample_negatives(train_df, sampling_method)
	return train_df




def add_pos_scores(q_embeddings, d_embeddings, corpus_df:pd.DataFrame, train_df):
	q_vectors, d_vectors, idxs, c = [], [], [], 0
	corpus_df['idx'] = range(len(corpus_df)) #corpus_df.reset_index()
	for i, p_ids in enumerate(train_df['corpus-id']):
		sub_idxs = []
		for id in p_ids:
			q_vectors.append(q_embeddings[i,])
			d_idx = corpus_df.loc[id,'idx']
			d_vectors.append(d_embeddings[d_idx,])
			sub_idxs.append(c)
			c+=1
		idxs.append(sub_idxs)
	#assert len(q_vectors) == len(d_vectors) == len(train_set)
	scores = torch.bmm(torch.tensor(np.array(q_vectors)).unsqueeze(1),  torch.tensor(np.array(d_vectors)).unsqueeze(-1)).squeeze().numpy()
	pos_scores = [[scores[i] for i in j] for j in idxs]
	train_df['pos_scores'] = pos_scores
	return train_df





def get_parts(dataset_id):
	hf_id = DATASETS[dataset_id]['hf']
	
	if dataset_id == 'MSMARCO-NL':
		corpus = load_dataset('unicamp-dl/mmarco', 'collection-dutch')['collection'].rename_column('id','_id')
		queries = load_dataset('unicamp-dl/mmarco', 'queries-dutch', split='train').rename_column('id', '_id')
		url = "https://huggingface.co/datasets/unicamp-dl/mmarco/resolve/main/data/triples.train.ids.small.tsv"
		train_qrels = pd.read_csv(url, delimiter='\t', names=['query-id','corpus-id', 'n_id'])
		train_qrels.drop(['n_id'], axis=1)
	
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
		queries = load_dataset(hf_id, 'queries')['queries']
		train_qrels = load_dataset(hf_id, split='train').to_pandas()
	return corpus, queries, train_qrels





def build_neg_dataset_marco(hn_model, dataset_id, args):
	prmpt = DATASETS[dataset_id]['prompt']
	corpus, queries, train_qrels = get_parts(dataset_id) #.select(range(50000))
	corpus_df = corpus.to_pandas().set_index('_id')
	queries_df = queries.to_pandas().set_index('_id')

	def add_texts_to_df(row):
		row['query'] = queries_df.loc[row['query-id'], 'text']
		try:
			row['pos'] = [corpus_df.loc[cid, 'text'] for cid in row['corpus-id']]
		except: row['pos'] = None
		return row
	
	train_qrels_df = train_qrels.groupby('query-id').agg(list).reset_index()
	train_df = train_qrels_df.apply(add_texts_to_df, axis=1).dropna()
	train_queries = [add_instruct(q, prmpt) for q in train_df['query'].tolist()]
	docs = corpus['text']

	train_q_embeddings = hn_model.encode(train_queries, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	doc_embeddings = hn_model.encode(docs, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	
	print('Search ...')
	negs = util.semantic_search(train_q_embeddings, doc_embeddings, top_k= args.k)
	print('Getting positive scores ...')
	train_df = add_pos_scores(train_q_embeddings, doc_embeddings, corpus_df, train_df, train_qrels)
	#json.dump(negs, open(f'{dataset_id}-{args.k}-negs-e5li.json','w'))
	print('Removing pos ...')
	train_df = add_negatives(negs, corpus_df, train_df)
	train_df = train_df.set_index('idx') #, sampling_method='perc-topk')
	train_df = Dataset.from_pandas(train_df).remove_columns(['pos']).rename_column('corpus-id', 'pos-ids')
	return train_df




def build_neg_dataset(hn_model, dataset_id, args):
	hf_id, prmpt = DATASETS[dataset_id]['hf'], DATASETS[dataset_id]['prompt']
	corpus, queries, train_qrels = get_parts(dataset_id) #.select(range(50000))
	corpus_df = corpus.to_pandas().set_index('_id')
	has_title = 'title' in corpus_df.columns
	passage_content = ['title', 'text'] if has_title else ['text']
	queries_df = queries.to_pandas().set_index('_id')

	def add_texts_to_df(row):
		row['query'] = queries_df.loc[row['query-id'], 'text']
		try:
			row['pos'] = ['\n'.join(corpus_df.loc[cid][passage_content].tolist()).strip() for cid in row['corpus-id']]
		except: row['pos'] = None
		return row
	
	train_qrels_df = train_qrels.groupby('query-id').agg(list).reset_index()
	train_df = train_qrels_df.apply(add_texts_to_df, axis=1).dropna()
	train_queries = [add_instruct(q, prmpt) for q in train_df['query'].tolist()]

	docs = [f'{t}\n{d}'.strip() for t,d in zip(corpus['title'], corpus['text'])] if has_title else corpus['text']

	train_q_embeddings = hn_model.encode(train_queries, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	doc_embeddings = hn_model.encode(docs, normalize_embeddings=True, show_progress_bar=True, batch_size=1024)
	
	print('Search ...')
	negs = util.semantic_search(train_q_embeddings, doc_embeddings, top_k= args.k)
	print('Getting positive scores ...')
	train_df = add_pos_scores(train_q_embeddings, doc_embeddings, corpus_df, train_df)
	#json.dump(negs, open(f'{dataset_id}-{args.k}-negs-e5li.json','w'))
	print('Removing pos ...')
	train_df = add_negatives(negs, corpus_df, train_df)
	train_df = train_df.set_index('idx') #, sampling_method='perc-topk')
	#columns = ["query-id", "pos-ids", "score", "query", "pos_scores", "negs", "idx"]
	if "score" not in train_df.columns: train_df["score"] = ['']*len(train_df)
	train_df = Dataset.from_pandas(train_df).remove_columns(['pos']).rename_column('corpus-id', 'pos-ids')
	
	return train_df





ALL_DATASETS = ['FiQA-NL', 'FEVER-NL','HotpotQA-NL', 'SQuAD-NL', 'Quora-NL', 'MSMARCO-NL', 'QA3-NL', 'ULTRA-NL']
config_ids = {'FEVER-NL':'fevr','HotpotQA-NL':'hpqa', 'SQuAD-NL':'squd', 'Quora-NL':'qura', 'MSMARCO-NL':'mrco'}

def main(args):
	print('Building the datasets ...')
	hn_model = SentenceTransformer('intfloat/multilingual-e5-large-instruct', model_kwargs={'torch_dtype': torch.float16})
	for dataset_id in ALL_DATASETS[:1]:
		print(f'Creating {dataset_id} ...')
		if dataset_id != 'MSMARCO-NL':
			processed_dataset = build_neg_dataset(hn_model, dataset_id, args)
			processed_dataset.to_json(f'{dataset_id}-{args.k}negs_me5li.jsonl')
			processed_dataset.push_to_hub(args.repo_id, config_name=config_ids[dataset_id])
		else:
			processed_dataset = build_neg_dataset_marco(hn_model, args)
			processed_dataset.to_json(f'{dataset_id}-{args.k}negs_me5li.jsonl')
			processed_dataset.push_to_hub(args.repo_id, config_name=config_ids[dataset_id])
		#dataset_k_ng.to_json(f'test/{dataset_id}-{args.k}negs.jsonl')









if __name__ == '__main__':
	parser = ArgumentParser()
	parser.add_argument('--k', default=200)
	parser.add_argument('--repo_id', default='Ehsanl/RetNLneg')
	args = parser.parse_args()
	main(args)
