import argparse
import csv
import os
import pickle
import random
import json
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from collections import OrderedDict
from selection_utils import semantic_score
import argparse
from argparse import ArgumentParser

PROMPT_DICT_ALPACA = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response: "
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response: "
    ),
}


def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():

    llama_version = 'llama-3-fs'
    factuality_result = load_json(f'./data/{llama_version}/consistency_result_with_response.json')
    parser = ArgumentParser()

    parser.add_argument('--start_index', type=int, default=0)
    parser.add_argument('--end_index', type=int, default=52002)
    parser.add_argument('--max_length',type=int, default=512)
    parser.add_argument('--sampling_num', type=int, default=10)
    args = parser.parse_args()
    start_index = args.start_index
    end_index = args.end_index

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Set a seed value
    seed_value = 10
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)


    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
    model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-large-mnli").to(device)

    for data_temp in tqdm(factuality_result[start_index:end_index]):
        # print(data_temp.keys())
        if 'response' not in data_temp.keys():
            final_score = 0.001
            data_temp['semantic_score'] = float(final_score)
            print('data without response, skip this data')
            continue
        
        generated_texts = [str(item) for item in data_temp['response'][:args.sampling_num]]
        unique_generated_texts = list(OrderedDict.fromkeys(generated_texts).keys())

        if data_temp['input'] != '':
            prompt = PROMPT_DICT_ALPACA['prompt_input'].format_map({"instruction":data_temp['instruction'], 'input':data_temp['input']})
        else:
            prompt = PROMPT_DICT_ALPACA['prompt_no_input'].format_map({"instruction":data_temp['instruction']})

        semantic_set_ids = {}
        for index, answer in enumerate(unique_generated_texts):
            semantic_set_ids[answer] = index

        if len(unique_generated_texts) > 1:

            # Evalauate semantic similarity

            all_tested_answer_list = []
            for i, reference_answer in enumerate(unique_generated_texts):
                tested_answer_list_i = []
                for j in range(i + 1, len(unique_generated_texts)):

                    qa_1 =  unique_generated_texts[i]
                    qa_2 =  unique_generated_texts[j]
                    
                    tokenized_qa_1 = tokenizer.encode(qa_1, padding=False, return_tensors="pt", add_special_tokens=False)[0]
                    tokenized_qa_2 = tokenizer.encode(qa_2, padding=False, return_tensors="pt", add_special_tokens=False)[0]


                    if len(tokenized_qa_1) > args.max_length:
                        qa_1 = tokenizer.decode(tokenized_qa_1[-args.max_length:], skip_special_tokens=True)
                    if len(tokenized_qa_2) > args.max_length:
                        qa_2 = tokenizer.decode(tokenized_qa_2[-args.max_length:], skip_special_tokens=True)

                    input = qa_1 + ' [SEP] ' + qa_2
                    all_tested_answer_list.append(input)

                    reverse_input = qa_2 + ' [SEP] ' + qa_1
                    all_tested_answer_list.append(reverse_input)

            encoding = tokenizer.batch_encode_plus(all_tested_answer_list, padding=True, return_tensors='pt')
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            with torch.no_grad():  
                outputs = model(input_ids, attention_mask=attention_mask)
            
            prediction = outputs.logits

            predicted_label = torch.argmax(prediction, dim=1)


            i = 0
            j = i + 1

            for label_index in range(0,len(predicted_label),2):
                label = predicted_label[label_index].item()
                next_label = predicted_label[label_index+1].item()
                if 2 == label and 2 == next_label:
                    semantic_set_ids[unique_generated_texts[j]] = semantic_set_ids[unique_generated_texts[i]]

                j = j + 1
                if j == len(unique_generated_texts):
                    i = i + 1
                    j = i + 1
            torch.cuda.empty_cache()


        list_of_semantic_ids = [semantic_set_ids[x] for x in generated_texts]
        test_input_sentence = data_temp['output']

        matches = []
        for qa_2 in generated_texts:
            qa_1 = test_input_sentence

            tokenized_qa_1 = tokenizer.encode(qa_1, padding=False, return_tensors="pt", add_special_tokens=False)[0]
            tokenized_qa_2 = tokenizer.encode(qa_2, padding=False, return_tensors="pt", add_special_tokens=False)[0]

            if len(tokenized_qa_1) > args.max_length:
                qa_1 = tokenizer.decode(tokenized_qa_1[-args.max_length:], skip_special_tokens=True)
            
            if len(tokenized_qa_2) > args.max_length:
                qa_2 = tokenizer.decode(tokenized_qa_2[-args.max_length:], skip_special_tokens=True)
                
            input = qa_1 + ' [SEP] ' + qa_2

            encoded_input = tokenizer.encode(input)
            prediction = model(torch.tensor(torch.tensor([encoded_input]), device=device))['logits']

            predicted_label = torch.argmax(prediction, dim=1).item()

            reverse_input = qa_2 + ' [SEP] ' + qa_1

            encoded_reverse_input = tokenizer.encode(reverse_input)
            reverse_prediction = model(torch.tensor(torch.tensor([encoded_reverse_input]), device=device))['logits']

            reverse_predicted_label = torch.argmax(reverse_prediction, dim=1).item()

            torch.cuda.empty_cache()
            matches.append(predicted_label == 2 and reverse_predicted_label == 2)

        data_temp['semantic_score'] = semantic_score(list_of_semantic_ids, matches)
        torch.cuda.empty_cache()

    with open(f'./data/{llama_version}/consistency_result_with_response_semantic_sampling{args.sampling_num}_{start_index}_{end_index}.json', 'w') as f:
        json.dump(factuality_result[start_index:end_index], f, indent=4)

if __name__ == '__main__':
    main()

