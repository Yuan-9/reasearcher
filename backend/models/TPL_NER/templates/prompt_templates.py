SYSTEM_MESSAGE = "You are a military weapons expert."

NER_P1 = """Task: Perform a named entity recognition task on sentences
Input: first give you 5 sentences and their named entity recognition results
Requirements: 1. Refer to the 5 sentences of Support and complete the named entity recognition task of the sentences in the Query sentence.
2. Only output entities whose category belongs to the type list.
3. Reply in the form of a table with two columns, one row for each identified entity, e.g:Entity Name | Entity Type
--- | ---
predicted entity | type of prediction"""

NER_P2 = """Refer to the 5 sentences of Support to complete the named entity recognition task of the sentences in the Query sentence. Entity types must belong to the type list.
Reply as a two-column table, one identifying entity per line, for example: EntityName | EntityType
--- | ---
predicted entity | type of prediction"""

# inter-5-1:{'span_precision': 0.3568965517241379, 'span_recall': 0.6349693251533742, 'eval_span_f1': 0.45695364238410596, 'class_precision': 0.3137931034482759, 'class_recall': 0.558282208588957, 'eval_class_f1': 0.40176600441501104}
# intra-10-1:{'span_precision': 0.4250614250614251, 'span_recall': 0.7769461077844312, 'eval_span_f1': 0.5494970884065643, 'class_precision': 0.3202293202293202, 'class_recall': 0.5853293413173652, 'eval_class_f1': 0.41397564849126517}
NER_P3 = """What entities may be included in this sentence?
    
    The answer is two lists with title, one identifying entity per line, for example: 
    EntityName | EntityType
    --- | ---
    wolves in the throne room | art-music
    godspeed you! | art-music"""

# inter-5-1(zero-shot):{'span_precision': 0.5392670157068062, 'span_recall': 0.6149253731343284, 'eval_span_f1': 0.5746164574616458, 'class_precision': 0.4973821989528796, 'class_recall': 0.5671641791044776, 'eval_class_f1': 0.5299860529986052}
# intra-10-1(zero-shot):{'span_precision': 0.5416666666666666, 'span_recall': 0.6737804878048781, 'eval_span_f1': 0.6005434782608696, 'class_precision': 0.4485294117647059, 'class_recall': 0.5579268292682927, 'eval_class_f1': 0.4972826086956522}
# inter-5-1(few-shot):{'span_precision': 0.6175438596491228, 'span_recall': 0.5398773006134969, 'eval_span_f1': 0.5761047463175123, 'class_precision': 0.5754385964912281, 'class_recall': 0.5030674846625767, 'eval_class_f1': 0.5368248772504092}
# inter-5-1(few-shot-three-stage):{'span_precision': 0.6357142857142857, 'span_recall': 0.5460122699386503, 'eval_span_f1': 0.5874587458745875, 'class_precision': 0.6071428571428571, 'class_recall': 0.5214723926380368, 'eval_class_f1': 0.561056105610561}
# intra-10-1(few-shot-three-stage):{'span_precision': 0.6979332273449921, 'span_recall': 0.657185628742515, 'eval_span_f1': 0.6769468003084039, 'class_precision': 0.5214626391096979, 'class_recall': 0.49101796407185627, 'eval_class_f1': 0.5057825751734772}
NER_P4 = """Please copy the original text for the entity name. 

Respond in the form of a table , for example: 
    EntityName | EntityType
    --- | ---
    wolves in the throne room | art-music
    godspeed you! | art-music"""  # For example: "a season of stone in harvard 's alumni magazine", the entity must be "harvard 's alumni magazine" but not "harvard's alumni magazine"

# inter-5-1:{'span_precision': 0.5784883720930233, 'span_recall': 0.6104294478527608, 'eval_span_f1': 0.5940298507462686, 'class_precision': 0.5552325581395349, 'class_recall': 0.5858895705521472, 'eval_class_f1': 0.5701492537313433}
# intra-10-1:{'span_precision': 0.5514792899408284, 'span_recall': 0.6976047904191617, 'eval_span_f1': 0.6159947124917383, 'class_precision': 0.3881656804733728, 'class_recall': 0.49101796407185627, 'eval_class_f1': 0.43357567746199605}
NER_P5 = """You are a highly intelligent and accurate Named Entity Recognition (NER) system.\n"""

NER_P6 = """You are a highly intelligent and accurate Named Entity Recognition (NER) system.\n\n"""

# inter-5-1(zero-shot):{'span_precision': 0.7021276595744681, 'span_recall': 0.5061349693251533, 'eval_span_f1': 0.5882352941176471, 'class_precision': 0.6723404255319149, 'class_recall': 0.48466257668711654, 'eval_class_f1': 0.5632798573975044}
# intra-10-1(zero-shot):{'span_precision': 0.6194444444444445, 'span_recall': 0.6676646706586826, 'eval_span_f1': 0.6426512968299712, 'class_precision': 0.4652777777777778, 'class_recall': 0.5014970059880239, 'eval_class_f1': 0.4827089337175792}
# inter-5-1(few-shot):{'span_precision': 0.7021276595744681, 'span_recall': 0.5061349693251533, 'eval_span_f1': 0.5882352941176471, 'class_precision': 0.6723404255319149, 'class_recall': 0.48466257668711654, 'eval_class_f1': 0.5632798573975044}
# inter-10-1(few-shot):{'span_precision': 0.7255985267034991, 'span_recall': 0.6127527216174183, 'eval_span_f1': 0.6644182124789207, 'class_precision': 0.6924493554327809, 'class_recall': 0.5847589424572317, 'eval_class_f1': 0.6340640809443507}
# intra-5-1(few-shot）:{'span_precision': 0.7414965986394558, 'span_recall': 0.6606060606060606, 'eval_span_f1': 0.6987179487179487, 'class_precision': 0.6564625850340136, 'class_recall': 0.5848484848484848, 'eval_class_f1': 0.6185897435897435}
# intra-10-1(few-shot):{'span_precision': 0.7588235294117647, 'span_recall': 0.5793413173652695, 'eval_span_f1': 0.6570458404074703, 'class_precision': 0.6137254901960785, 'class_recall': 0.468562874251497, 'eval_class_f1': 0.5314091680814941}
# msra(zero-shot):{'span_precision': 0.5279329608938548, 'span_recall': 0.5271966527196653, 'eval_span_f1': 0.5275645498953245, 'class_precision': 0.505586592178771, 'class_recall': 0.504881450488145, 'eval_class_f1': 0.5052337752965805}
NER_P7 = """, for example: 
    EntityName | EntityType
    --- | ---
    wolves in the throne room | art-music
    godspeed you! | art-music"""

# inter-5-1(few-shot):{'span_precision': 0.6451612903225806, 'span_recall': 0.6134969325153374, 'eval_span_f1': 0.6289308176100629, 'class_precision': 0.6193548387096774, 'class_recall': 0.588957055214724, 'eval_class_f1': 0.6037735849056605}
# intra-10-1(few-shot):{'span_precision': 0.6844444444444444, 'span_recall': 0.6916167664670658, 'eval_span_f1': 0.68801191362621, 'class_precision': 0.5185185185185185, 'class_recall': 0.5239520958083832, 'eval_class_f1': 0.5212211466865226}
NER_P8 = """, for example: 
    EntityName | EntityType
    --- | ---
    wolves in the throne room | art-music
    godspeed you! | art-music\n"""

# msra(zero-shot):{'span_precision': 0.5271411338962606, 'span_recall': 0.6094839609483961, 'eval_span_f1': 0.5653298835705046, 'class_precision': 0.47406513872135103, 'class_recall': 0.5481171548117155, 'eval_class_f1': 0.5084087968952133}
NER_P9 = """, 例如: 
    实体名称 | 实体类型
    --- | ---
    中国致公党十一大 | organization
    中国致公党第十一次全国代表大会 | organization"""

# msra(zero-shot):{'span_precision': 0.43559322033898307, 'span_recall': 0.6522842639593909, 'eval_span_f1': 0.5223577235772358, 'class_precision': 0.40508474576271186, 'class_recall': 0.6065989847715736, 'eval_class_f1': 0.48577235772357724}
# msra(zero-shot)改进:{'span_precision': 0.49722735674676527, 'span_recall': 0.682741116751269, 'eval_span_f1': 0.5754010695187166, 'class_precision': 0.47504621072088726, 'class_recall': 0.6522842639593909, 'eval_class_f1': 0.5497326203208557}
# 专有{'span_precision': 0.65625, 'span_recall': 0.5271966527196653, 'eval_span_f1': 0.5846867749419954, 'class_precision': 0.6197916666666666, 'class_recall': 0.497907949790795, 'eval_class_f1': 0.5522041763341068}

# msra(zero-shot):{'span_precision': 0.3357664233576642, 'span_recall': 0.5132496513249651, 'eval_span_f1': 0.40595697738554876, 'class_precision': 0.3193430656934307, 'class_recall': 0.4881450488145049, 'eval_class_f1': 0.3861003861003861}
# msra(zero-shot)改进:{'span_precision': 0.6124794745484401, 'span_recall': 0.5202231520223152, 'eval_span_f1': 0.5625942684766213, 'class_precision': 0.5944170771756979, 'class_recall': 0.504881450488145, 'eval_class_f1': 0.5460030165912519}
# 专有{'span_precision': 0.5640394088669951, 'span_recall': 0.5812182741116751, 'eval_span_f1': 0.5725, 'class_precision': 0.5394088669950738, 'class_recall': 0.5558375634517766, 'eval_class_f1': 0.5474999999999999}

# crossner_ai_without_definition:{'span_precision': 0.786096256684492, 'span_recall': 0.4891846921797005, 'eval_span_f1': 0.6030769230769231, 'class_precision': 0.5311942959001783, 'class_recall': 0.33056017748197447, 'eval_class_f1': 0.40752136752136753}
# crossner_literature_without_definition:{'span_precision': 0.8806995627732667, 'span_recall': 0.623342175066313, 'eval_span_f1': 0.7300025886616618, 'class_precision': 0.6789506558401, 'class_recall': 0.48054818744473915, 'eval_class_f1': 0.5627750453015792}
# crossner_music_without_definition:{'span_precision': 0.8558091286307054, 'span_recall': 0.7452574525745257, 'eval_span_f1': 0.7967165620473201, 'class_precision': 0.6749654218533887, 'class_recall': 0.5877747666365553, 'eval_class_f1': 0.6283598905520682}
# crossner_politic_without_definition:{'span_precision': 0.7737281700835231, 'span_recall': 0.7275107091861018, 'eval_span_f1': 0.7499080093217221, 'class_precision': 0.6418628195393571, 'class_recall': 0.6035221323179438, 'eval_class_f1': 0.622102293634245}
# crossner_science_without_definition:{'span_precision': 0.8184121621621622, 'span_recall': 0.6294251380318285, 'eval_span_f1': 0.7115843583624013, 'class_precision': 0.65625, 'class_recall': 0.5047093212081845, 'eval_class_f1': 0.5705893152193867}

# crossner_ai:{'span_precision': 0.8155080213903744, 'span_recall': 0.5074875207986689, 'eval_span_f1': 0.6256410256410256, 'class_precision': 0.5757575757575758, 'class_recall': 0.35829173599556297, 'eval_class_f1': 0.44170940170940176}
# crossner_literature:{'span_precision': 0.8857655502392344, 'span_recall': 0.6547303271441203, 'eval_span_f1': 0.7529232333502796, 'class_precision': 0.6866028708133971, 'class_recall': 0.5075154730327144, 'eval_class_f1': 0.5836298932384341}
# crossner_music:{'span_precision': 0.8601231190150479, 'span_recall': 0.7573020174646191, 'eval_span_f1': 0.8054443554843875, 'class_precision': 0.7116963064295485, 'class_recall': 0.6266184884071063, 'eval_class_f1': 0.6664531625300241}
# crossner_politic:{'span_precision': 0.7932668329177057, 'span_recall': 0.7570204664445502, 'eval_span_f1': 0.7747199220652704, 'class_precision': 0.6718204488778055, 'class_recall': 0.6411232746311281, 'eval_class_f1': 0.6561130053580126}
# crossner_science(definition):{'span_precision': 0.8164349959116926, 'span_recall': 0.6485872036375446, 'eval_span_f1': 0.72289592760181, 'class_precision': 0.6717089125102208, 'class_recall': 0.5336148100032478, 'eval_class_f1': 0.5947511312217195}

# crossner_ai(gpt4)_without_definition:{'span_precision': 0.7076517150395778, 'span_recall': 0.7437603993344426, 'eval_span_f1': 0.7252568956192535, 'class_precision': 0.46912928759894457, 'class_recall': 0.4930671103716029, 'eval_class_f1': 0.4808004326663061}
# crossner_literature(gpt4)_without_definition:{'span_precision': 0.792250233426704, 'span_recall': 0.7502210433244916, 'eval_span_f1': 0.7706630336058129, 'class_precision': 0.5513538748832867, 'class_recall': 0.52210433244916, 'eval_class_f1': 0.536330608537693}
# crossner_music(gpt4)_without_definition:{'span_precision': 0.8210995542347697, 'span_recall': 0.8319783197831978, 'eval_span_f1': 0.8265031408914149, 'class_precision': 0.6582466567607727, 'class_recall': 0.666967780788919, 'eval_class_f1': 0.6625785222853724}
# crossner_politics(gpt4)_without_definition:{'span_precision': 0.7424864864864865, 'span_recall': 0.8172298905283198, 'eval_span_f1': 0.778067293531211, 'class_precision': 0.6177297297297297, 'class_recall': 0.6799143265111851, 'eval_class_f1': 0.647332049393905}
# crossner_science(gpt4)_without_definition:{'span_precision': 0.7844232665133092, 'span_recall': 0.7752517050990582, 'eval_span_f1': 0.7798105194380921, 'class_precision': 0.5586592178770949, 'class_recall': 0.5521273140630075, 'eval_class_f1': 0.5553740607644561}

NER_P10 = """['组织', '地点', '人物']"""

NER_P11 = """CrossNer Type Definition"""

# If not present, answer: none.\n
ner_s1_p = {
    'chinese': '''给定的句子为："{}"\n\n给定实体类型列表：{}\n\n在这个句子中，可能包含了哪些实体类型？\n如果不存在则回答：无\n按照元组形式回复，如 (实体类型1, 实体类型2, ……)：''',
    'english': '''The given sentence is "{}"\n\nGiven a list of entity types: {}\n\nWhat entity types may be included in this sentence?\nRespond as a list, e.g. [entity type 1, entity type 2, ......]:'''
}

ner_s2_p = {
    'chinese': '''根据给定的句子，请识别出其中类型是"{}"的实体。\n如果不存在则回答：无\n按照表格形式回复，表格有两列且表头为（实体类型，实体名称）:''',
    'english': '''According to the given sentence, please identify the entity whose type is "{}".\nIf not present, answer: none.\nRespond in the form of a table with two columns and a header of |entity type| entity name|:'''
}

entity_s1_p = {
    'chinese': '''给定的句子为："{}"\n\n给定实体类型列表：{}\n\n在这个句子中，可能包含了哪些实体类型？\n如果不存在则回答：无\n按照元组形式回复，如 (实体类型1, 实体类型2, ……)：''',
    'english': '''The given sentence is "{}"\n\nGiven a list of entity types: {}\n\nWhat are the possible types of {} in this sentence?\nRespond as a list, e.g. [entity type 1, entity type 2, ......]:'''
}

entity_s2_p = {
    'chinese': '''根据给定的句子，请识别出其中类型是"{}"的实体。\n如果不存在则回答：无\n按照表格形式回复，表格有两列且表头为（实体类型，实体名称）:''',
    'english': '''Given the sentence and type definition, which of {} is the type of '{}'?\nAnalyze and give explanations based on type definitions.\n'''
}

type_definition = {
    'person': """The name of a person should be annotated as a person entity.""",
    'politician': """The politician entity. If a person entity is a politician, you should label this person as a politician entity instead of a person entity.""",
    'location': """The location entity, including place, bridge, city, county and etc.""",
    'country': """The country entity.""",
    'event': """The event entity, which includes festival, war, summit, Campaign, and etc.""",
    'election': """The election entity. If an event entity is an election event, you should label it as an election entity instead of an event entity.""",
    'organization': """The organization entity.""",
    'politicalparty': """The political party entity. If an organization entity is a political party, you should label it as a political entity instead of an organization entity.""",
    'miscellaneous': """An entity needs to be classified as themiscellaneous type if it does not belong to any other category.""",
    'university': """The university entity.""",
    'discipline': """The discipline entity. It contains the areas and subareas of biology, chemistry and astrophysics, such as quantum chemistry.""",
    'theory': """The theory entity. It includes law and theory entities, such as ptolemaic planetary theories.""",
    'award': """The award entity.""",
    'scientist': """ If a person entity is a scientist, you should label this person as a scientist entity instead of a person entity.""",
    'protein': """The protein entity.""",
    'enzyme': """Notice that enzyme is a special type of protein. Hence, if a protein entity is an enzyme, you should label this protein as an enzyme entity instead of a protein entity.""",
    'chemicalelement': """The chemical element entity. Basically, this category contains the chemical elements from the periodic table.""",
    'chemicalcompound': """The chemical compound entity.If a chemical compound entity do not belong to protein or enzyme, you should label it as a chemical compound entity.""",
    'astronomicalobject': """The astronomical object entity.""",
    'academicjournal': """The academic journal entity.""",
    'musicgenre': """The music genre entity, such as country music, folk music and jazz.""",
    'song': """The song entity.""",
    'band': """The band entity. If an organization belongs to a band, you should label it as a band entity instead of an organization entity.""",
    'album': """ The album entity.""",
    'musical artist': """The musical artist entity. It a person is working on the music area(e.g., he/she is a singer, composer, or songwriter), you should label it as a musical artist entity instead of a person entity.""",
    'musical instrument': """ The musical instrument entity, such as piano.""",
    'book': """The book entity. """,
    'poem': """The poem entity.""",
    'writer': """The writer entity. If a person is working on literature (including writer, novelist, scriptwriter, poet, and etc), you should label it as a writer entity instead of a person entity.""",
    'magazine': """The magazine that publishes articles as well as any other literature work.""",
    'literarygenre': """The literary genre entity, such as novel and science fiction.""",
    'researcher': """The researcher entity. If a person is work-ing on research (including professor, Ph.D. student, re-searcher in companies, and etc), you should label it as a researcher entity instead of a person entity.""",
    'field': """The research field entity, such as machine learning, deep learning, and natural language processing.""",
    'task': """The specific task entity in the research field, such as machine translation and object detection.""",
    'product': """The product entity that includes the product(e.g.,a certain kind of robot like Pepper), system (e.g., facial recognition system) and toolkit (e.g., Tensorflow and PyTorch)""",
    'algorithm': """The algorithm entity. It contains algorithms (e.g., decision trees) and models (e.g, CNN and LSTM).""",
    'metrics': """The evaluation metrics, such as F1-score.""",
    'programminglanguage': """The programming language, such as Java and Python.""",
    'conference': """The conference entity. It contains conference and journal entities.""",
    'militaryweaponry': """Represents one or more weaponry entities, such as tanks, missiles, etc.""",
    'militaryrank': """Indicates the rank of a soldier, such as company commander, battalion commander, etc.""",
    'militaryincident': """Indicates military-related equipment exhibitions, military exercises, etc.""",
    'militaryorganization': """Indicates military organizations, institutions, companies, administrative units, etc.""",
    'place': """Represents entities such as places and regions""",
    'figure': """Indicates a person's name"""
}
