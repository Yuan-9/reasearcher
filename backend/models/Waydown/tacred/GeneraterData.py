from datetime import datetime
import json
import random

dict = {
    'PERSONPERSON': ["per:alternate_names", "per:spouse", "per:children", "per:parents", "per:siblings",
                     "per:other_family", 'no_relation'],
    'PERSONMISC': ["per:alternate_names", 'no_relation'],
    'PERSONDATE': ["per:date_of_birth", "per:date_of_death", 'no_relation'],
    'PERSONNUMBER': ["per:age", 'no_relation'],
    'PERSONDURATION': ["per:age", 'no_relation'],
    'PERSONCOUNTRY': ["per:country_of_birth", "per:origin", "per:country_of_death", "per:countries_of_residence",
                      'no_relation'],
    'PERSONSTATE_OR_PROVINCE': ["per:state or province_of_birth", "per:state or province_of_death",
                                "per:state or provinces_of_residence", 'no_relation'],
    'PERSONCITY': ["per:city_of_birth", "per:city_of_death", "per:cities_of_residence", 'no_relation'],
    'PERSONLOCATION': ["per:city_of_birth", 'per:origin', 'per:city_of_death', 'per:cities_of_residence',
                       'no_relation'],
    'PERSONNATIONALITY': ["per:origin", 'per:countries_of_residence', 'no_relation'],
    'PERSONCAUSE_OF_DEATH': ["per:cause_of_death", 'no_relation'],
    'PERSONORGANIZATION': ["per:schools_attended", 'per:employee_of', 'no_relation'],
    'PERSONTITLE': ['per:title', 'no_relation'],
    'PERSONRELIGION': ['per:religion', 'no_relation'],
    'PERSONCRIMINAL_CHARGE': ['per:charges', 'no_relation'],
    'ORGANIZATIONORGANIZATION': ['org:alternate_names', 'org:members', 'org:subsidiaries', 'org:parents',
                                 'org:shareholders', 'no_relation'],
    'ORGANIZATIONMISC': ['org:alternate_names', 'no_relation'],
    'ORGANIZATIONRELIGION': ['org:political/religious_affiliation', 'no_relation'],
    'ORGANIZATIONIDEOLOGY': ['org:political/religious_affiliation', 'no_relation'],
    'ORGANIZATIONPERSON': ['org:top_members/employees', 'org:founded_by', 'org:shareholders', 'no_relation'],
    'ORGANIZATIONNUMBER': ['org:number_of_employees/members', 'no_relation'],
    'ORGANIZATIONCOUNTRY': ['org:members', 'org:parents', 'org:country_of_headquarters', 'no_relation'],
    'ORGANIZATIONLOCATION': ['org:subsidiaries', 'org:city_of_headquarters', 'no_relation'],
    'ORGANIZATIONDATE': ['org:founded', 'org:dissolved', 'no_relation'],
    'ORGANIZATIONSTATE_OR_PROVINCE': ['org:state or province_of_headquarters', 'no_relation'],
    'ORGANIZATIONCITY': ['org:city_of_headquarters', 'no_relation'],
    'ORGANIZATIONURL': ['org:website', 'no_relation']
}


def remove_colon_and_before(l):
    # 使用split()方法以':'为分隔符分割字符串，最大分割次数设为1
    l1=l.copy()
    for i in range(len(l1)):
        parts = l1[i].split(':', 1)
        # 如果字符串中存在':'，则返回第一次出现':'之后的所有内容
        if len(parts) > 1:
            l1[i] = parts[1]
    return l1


def main(K, examples):
    # 从train创建dict
    dict = {}
    type_file = open('data/gold/train.gold', 'r', encoding='utf8')
    type_list = [line.strip() for line in type_file]

    train_file = open('data/json/train.json', 'r', encoding='utf8')
    train_list = json.load(train_file)

    for train_index, train_item in enumerate(train_list):
        key = train_item['subj_type'] + train_item['obj_type']

        # 检查这个key是否已经在relation_dict中
        if key not in dict:
            # 如果不在，初始化这个key，值为['no_relation']
            dict[key] = ['no_relation']

        # 检查type_list[train_index]是否已经在对应的列表中
        if type_list[train_index] not in dict[key]:
            # 如果不在，将其加入到列表中
            dict[key].append(type_list[train_index])

    # 读取训练文件
    train_dict_key = set()
    for key in dict:
        train_dict_key.update(dict[key])
    train_dict = {element.replace(' ', ''): [] for element in train_dict_key}

    type_file = open('data/gold/train.gold', 'r', encoding='utf8')
    type_list = [line.strip() for line in type_file]

    train_file = open('data/json/train.json', 'r', encoding='utf8')
    train_list = json.load(train_file)

    for train_index, train_item in enumerate(train_list):
        head_tokens = train_item['token'][train_item['subj_start']:train_item['subj_end'] + 1]
        head_entity = ' '.join(head_tokens)

        tail_tokens = train_item['token'][train_item['obj_start']:train_item['obj_end'] + 1]
        tail_entity = ' '.join(tail_tokens)

        train_template = {
            "tokens": train_item['token'],
            "h": [head_entity, train_item['subj_type'],
                  [list(range(train_item['subj_start'], train_item['subj_end'] + 1))]],
            "t": [tail_entity, train_item['obj_type'],
                  [list(range(train_item['obj_start'], train_item['obj_end'] + 1))]]
        }

        train_dict[type_list[train_index]].append(train_template)

    # 生成fewrel格式测试文件
    correct_file = open('data/gold/test.gold', 'r', encoding='utf8')
    correct_list = [line.strip() for line in correct_file]

    test_file = open('data/json/test.json', 'r', encoding='utf8')
    test_list = json.load(test_file)

    fewrel_list = []
    answer_list=[]
    for test_index,test_item in enumerate(test_list):
        head_tokens = test_item['token'][test_item['subj_start']:test_item['subj_end'] + 1]
        head_entity = ' '.join(head_tokens)

        tail_tokens = test_item['token'][test_item['obj_start']:test_item['obj_end'] + 1]
        tail_entity = ' '.join(tail_tokens)

        meta_train = []
        for type in dict[test_item['subj_type'] + test_item['obj_type']]:
            # 从train_dict[type]中随机选K个元素组成一个list
            meta_train.append(random.sample(train_dict[type], K))

        fewrel_template = {
            "meta_test": {
                "tokens": test_item['token'],
                "h": [head_entity, test_item['subj_type'],
                      [list(range(test_item['subj_start'], test_item['subj_end'] + 1))]],
                "t": [tail_entity, test_item['obj_type'],
                      [list(range(test_item['obj_start'], test_item['obj_end'] + 1))]]
            },
            "relation": remove_colon_and_before(dict[test_item['subj_type'] + test_item['obj_type']]),
            "meta_train": meta_train,
            "back_map": list(range(len(dict[test_item['subj_type'] + test_item['obj_type']])))
        }

        fewrel_list.append(fewrel_template)

        flag=False
        for i in range(len(dict[test_item['subj_type'] + test_item['obj_type']])):
            if correct_list[test_index] == dict[test_item['subj_type'] + test_item['obj_type']][i]:
                answer_list.append(i)
                flag=True
                break
        if not flag:
            print("Warning!")
            return

    indices = random.sample(range(len(fewrel_list)), examples)
    sampled_text_list = [fewrel_list[index] for index in indices]
    sampled_answer_list=[answer_list[index] for index in indices]

    t=str(datetime.now().strftime("%m-%d_%H-%M-%S"))
    with open('K' + str(K) + 'examples' + str(examples)+'-' + t + '.json', 'w',
              encoding='utf-8') as f:
        json.dump(sampled_text_list, f, ensure_ascii=False)

    with open('K' + str(K) + 'examples' + str(examples)+'-' + t + 'answer'+'.json', 'w',
              encoding='utf-8') as f:
        json.dump(sampled_answer_list, f, ensure_ascii=False)

if __name__ == '__main__':
    main(K=4, examples=1000)
