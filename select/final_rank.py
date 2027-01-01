import json
import argparse

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def combine_ranks(familiarity, quality):
    """Average each sample's two one-based ranks, breaking ties by familiarity."""
    if len(familiarity) != len(quality):
        raise ValueError("Familiarity and quality rankings have different lengths")

    # Use one identity scheme for both files, even if just one file lacks IDs.
    use_ids = all(item.get('id') not in (None, '') for rows in (familiarity, quality) for item in rows)

    def sample_key(item):
        if use_ids:
            return item['id']
        fields = (item['instruction'], item.get('input', ''), item['output'])
        return json.dumps(fields, sort_keys=True, ensure_ascii=False)

    quality_ranks = {}
    for rank, item in enumerate(quality, start=1):
        key = sample_key(item)
        if key in quality_ranks:
            raise ValueError(f"Duplicate sample at quality rank {rank}")
        quality_ranks[key] = rank

    combined = []
    for rank, item in enumerate(familiarity, start=1):
        # Consume each key exactly once: a duplicate cannot silently replace a sample.
        quality_rank = quality_ranks.pop(sample_key(item), None)
        if quality_rank is None:
            raise ValueError(f"Duplicate or unmatched sample at familiarity rank {rank}")
        combined.append({
            **item,
            'index': rank,
            'familiarity_rank': rank,
            'quality_rank': quality_rank,
            'order_index': (rank + quality_rank) / 2,
        })

    return sorted(combined, key=lambda item: item['order_index'])


def main():
    # 设置命令行参数
    llama_version = 'llama-3-fs'
    sampling_num = '10'

    # 输入为已经完成排序的数据
    parser = argparse.ArgumentParser()
    parser.add_argument('--quality_data', type=str, default='./data/ori/car_quality_result.json')
    parser.add_argument('--factuality_data', type=str, default=f'./data/{llama_version}/sampling{sampling_num}_cons_semantic_sorted.json')
    args = parser.parse_args()
    quality_result = load_json(args.quality_data)
    factuality_result = load_json(args.factuality_data)


    factuality_result = combine_ranks(factuality_result, quality_result)
    for item in factuality_result:
        if isinstance(item['output'], dict):
            item['output'] = str(item['output'])

    #  综合考虑quality 、se 、 cons
    # 注意数据比例
    # gpt 003
    with open(f"./data/{llama_version}/sampling{sampling_num}_se_cons_quality_5percent.json", 'w') as f:
        json.dump(factuality_result[0:5000], f, indent=4)





if __name__ == '__main__':
    main()
