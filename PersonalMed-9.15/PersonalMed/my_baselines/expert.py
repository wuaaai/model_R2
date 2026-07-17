# 急症编码列表（基于医学专业知识）
急症编码 = {
    # 感染性疾病 - 生命威胁    19
    '2',    # Septicemia (except in labor) 败血症
    '76',   # Meningitis (except that caused by tuberculosis or sexually transmitted disease) 脑膜炎
    '77',   # Encephalitis (except that caused by tuberculosis or sexually transmitted disease) 脑炎
    '122',  # Pneumonia (except that caused by tuberculosis or sexually transmitted disease) 肺炎
    '129',  # Aspiration pneumonitis; food/vomitus 吸入性肺炎
    '153',  # Gastrointestinal hemorrhage 胃肠道出血
    '157',  # Acute and unspecified renal failure 急性肾衰竭
    '159',  # Urinary tract infections 尿路感染（严重时）
    '177',  # Spontaneous abortion 自然流产
    '178',  # Induced abortion 人工流产
    '179',  # Postabortion complications 流产并发症
    '180',  # Ectopic pregnancy 异位妊娠
    '182',  # Hemorrhage during pregnancy; abruptio placenta; placenta previa 妊娠出血
    '184',  # Early or threatened labor 早产或先兆临产
    '197',  # Skin and subcutaneous tissue infections 皮肤软组织感染
    '201',  # Infective arthritis and osteomyelitis 感染性关节炎和骨髓炎
    '241',  # Poisoning by psychotropic agents 精神药物中毒
    '242',  # Poisoning by other medications and drugs 其他药物中毒
    '243',  # Poisoning by nonmedicinal substances 非药物物质中毒
    
    # 心血管系统急症    9
    '100',  # Acute myocardial infarction 急性心肌梗死
    '107',  # Cardiac arrest and ventricular fibrillation 心脏骤停
    '108',  # Congestive heart failure; nonhypertensive 充血性心力衰竭
    '109',  # Acute cerebrovascular disease 急性脑血管病
    '116',  # Aortic and peripheral arterial embolism or thrombosis 动脉栓塞
    '118',  # Phlebitis; thrombophlebitis and thromboembolism 静脉炎和血栓
    '131',  # Respiratory failure; insufficiency; arrest (adult) 呼吸衰竭
    '148',  # Peritonitis and intestinal abscess 腹膜炎
    '249',  # Shock 休克
    
    # 神经系统急症   3
    '85',   # Coma; stupor; and brain damage 昏迷和脑损伤
    '227',  # Spinal cord injury 脊髓损伤
    '233',  # Intracranial injury 颅内损伤
    '83',   # Epilepsy; convulsions 癫痫
    
    # 创伤和外科急症     10
    '225',  # Joint disorders and dislocations; trauma-related 创伤性关节脱位
    '226',  # Fracture of neck of femur (hip) 股骨颈骨折
    '228',  # Skull and face fractures 颅面骨折
    '229',  # Fracture of upper limb 上肢骨折
    '230',  # Fracture of lower limb 下肢骨折
    '231',  # Other fractures 其他骨折
    '234',  # Crushing injury or internal injury 挤压伤或内伤
    '235',  # Open wounds of head; neck; and trunk 头颈躯干开放伤
    '236',  # Open wounds of extremities 肢体开放伤
    '240',  # Burns 烧伤
    '2601', # E Codes: Cut/pierce 切割刺伤
    '2602', # E Codes: Drowning/submersion 溺水
    '2603', # E Codes: Fall 跌倒
    '2604', # E Codes: Fire/burn 火灾烧伤
    '2605', # E Codes: Firearm 枪伤
    '2606', # E Codes: Machinery 机械伤
    '2607', # E Codes: Motor vehicle traffic (MVT) 机动车交通伤
    '2608', # E Codes: Pedal cyclist; not MVT 非机动车交通伤
    '2609', # E Codes: Pedestrian; not MVT 行人交通伤
    '2610', # E Codes: Transport; not MVT 其他交通伤
    '2611', # E Codes: Natural/environment 自然环境伤
    '2612', # E Codes: Overexertion 过度劳累
    '2613', # E Codes: Poisoning 中毒
    '2614', # E Codes: Struck by; against 被击中撞击
    
    # 其他急症   6
    '60',   # Acute posthemorrhagic anemia 急性失血性贫血
    '62',   # Coagulation and hemorrhagic disorders 凝血和出血性疾病
    '160',  # Calculus of urinary tract 泌尿系结石（引起梗阻时）
    '190',  # Fetal distress and abnormal forces of labor 胎儿窘迫
    '245',  # Syncope 晕厥
    '248',  # Gangrene 坏疽
    '220',  # Intrauterine hypoxia and birth asphyxia 宫内缺氧和出生窒息
    '223',  # Birth trauma 出生外伤
    '250',  # Nausea and vomiting 恶心呕吐
    '251',  # Abdominal pain 腹痛
    '252',  # Malaise and fatigue 不适和疲劳
    '253',  # Allergic reactions 过敏反应
}

# 非急症编码列表（慢性病和常规疾病）
非急症编码 = {
    '.Z',   # Overall 总体
    '.',    # No diagnosis 无诊断
    '.A',   # Invalid diagnosis 无效诊断
    '1',    # Tuberculosis 结核病（慢性）
    '3',    # Bacterial infection; unspecified site 细菌感染（非特指）
    '4',    # Mycoses 真菌病（慢性）
    '5',    # HIV infection HIV感染（慢性）
    '6',    # Hepatitis 肝炎（慢性）
    '7',    # Viral infection 病毒感染（非急性）
    '8',    # Other infections; including parasitic 其他感染（慢性）
    '9',    # Sexually transmitted infections 性传播疾病（慢性）
    '10',   # Immunizations and screening 免疫接种和筛查
    '11',   # Cancer of head and neck 头颈部癌症
    '12',   # Cancer of esophagus 食管癌
    '13',   # Cancer of stomach 胃癌
    '14',   # Cancer of colon 结肠癌
    '15',   # Cancer of rectum and anus 直肠和肛门癌
    '16',   # Cancer of liver and intrahepatic bile duct 肝癌
    '17',   # Cancer of pancreas 胰腺癌
    '18',   # Cancer of other GI organs 其他消化道癌症
    '19',   # Cancer of bronchus; lung 肺癌
    '20',   # Cancer; other respiratory 其他呼吸系统癌症
    '21',   # Cancer of bone and connective tissue 骨和结缔组织癌
    '22',   # Melanomas of skin 皮肤黑色素瘤
    '23',   # Other non-epithelial cancer of skin 其他皮肤癌
    '24',   # Cancer of breast 乳腺癌
    '25',   # Cancer of uterus 子宫癌
    '26',   # Cancer of cervix 宫颈癌
    '27',   # Cancer of ovary 卵巢癌
    '28',   # Cancer of other female genital organs 其他女性生殖器官癌
    '29',   # Cancer of prostate 前列腺癌
    '30',   # Cancer of testis 睾丸癌
    '31',   # Cancer of other male genital organs 其他男性生殖器官癌
    '32',   # Cancer of bladder 膀胱癌
    '33',   # Cancer of kidney and renal pelvis 肾和肾盂癌
    '34',   # Cancer of other urinary organs 其他泌尿器官癌
    '35',   # Cancer of brain and nervous system 脑和神经系统癌
    '36',   # Cancer of thyroid 甲状腺癌
    '37',   # Hodgkin`s disease 霍奇金病
    '38',   # Non-Hodgkin`s lymphoma 非霍奇金淋巴瘤
    '39',   # Leukemias 白血病
    '40',   # Multiple myeloma 多发性骨髓瘤
    '41',   # Cancer; other and unspecified primary 其他和未指明的原发癌
    '42',   # Secondary malignancies 继发性恶性肿瘤
    '43',   # Malignant neoplasm without specification of site 未指明部位的恶性肿瘤
    '44',   # Neoplasms of unspecified nature or uncertain behavior 性质未定或行为不确定的肿瘤
    '45',   # Maintenance chemotherapy; radiotherapy 化疗放疗维持治疗
    '46',   # Benign neoplasm of uterus 子宫良性肿瘤
    '47',   # Other and unspecified benign neoplasm 其他和未指明的良性肿瘤
    '48',   # Thyroid disorders 甲状腺疾病
    '49',   # Diabetes mellitus without complication 无并发症糖尿病
    '50',   # Diabetes mellitus with complications 有并发症糖尿病
    '51',   # Other endocrine disorders 其他内分泌疾病
    '52',   # Nutritional deficiencies 营养缺乏
    '53',   # Disorders of lipid metabolism 脂质代谢紊乱
    '54',   # Gout and other crystal arthropathies 痛风和其他晶体性关节病
    '55',   # Fluid and electrolyte disorders 水电解质紊乱
    '56',   # Cystic fibrosis 囊性纤维化
    '57',   # Immunity disorders 免疫疾病
    '58',   # Other nutritional; endocrine; and metabolic disorders 其他营养内分泌代谢疾病
    '59',   # Deficiency and other anemia 贫血
    '61',   # Sickle cell anemia 镰状细胞贫血
    '63',   # Diseases of white blood cells 白细胞疾病
    '64',   # Other hematologic conditions 其他血液病
    '650',  # Adjustment disorders 适应障碍
    '651',  # Anxiety disorders 焦虑障碍
    '652',  # Attention-deficit, conduct, and disruptive behavior disorders 注意力缺陷等行为障碍
    '653',  # Delirium, dementia, and amnestic and other cognitive disorders 谵妄痴呆等认知障碍
    '654',  # Developmental disorders 发育障碍
    '655',  # Disorders usually diagnosed in infancy, childhood, or adolescence 婴幼儿青少年期疾病
    '656',  # Impulse control disorders, NEC 冲动控制障碍
    '657',  # Mood disorders 情绪障碍
    '658',  # Personality disorders 人格障碍
    '659',  # Schizophrenia and other psychotic disorders 精神分裂症等精神病性障碍
    '660',  # Alcohol-related disorders 酒精相关障碍
    '661',  # Substance-related disorders 物质相关障碍
    '662',  # Suicide and intentional self-inflicted injury 自杀和故意自伤
    '663',  # Screening and history of mental health and substance abuse codes 精神健康和物质滥用筛查史
    '670',  # Miscellaneous mental health disorders 其他精神健康障碍
    '78',   # Other CNS infection and poliomyelitis 其他中枢神经系统感染
    '79',   # Parkinson`s disease 帕金森病
    '80',   # Multiple sclerosis 多发性硬化症
    '81',   # Other hereditary and degenerative nervous system conditions 其他遗传性和退行性神经系统疾病
    '82',   # Paralysis 瘫痪

    '84',   # Headache; including migraine 头痛
    '86',   # Cataract 白内障
    '87',   # Retinal detachments; defects; vascular occlusion; and retinopathy 视网膜疾病
    '88',   # Glaucoma 青光眼
    '89',   # Blindness and vision defects 视力缺陷
    '90',   # Inflammation; infection of eye 眼部炎症感染
    '91',   # Other eye disorders 其他眼病
    '92',   # Otitis media and related conditions 中耳炎及相关疾病
    '93',   # Conditions associated with dizziness or vertigo 眩晕相关疾病
    '94',   # Other ear and sense organ disorders 其他耳和感觉器官疾病
    '95',   # Other nervous system disorders 其他神经系统疾病
    '96',   # Heart valve disorders 心脏瓣膜疾病
    '97',   # Peri-; endo-; and myocarditis; cardiomyopathy 心肌炎心肌病
    '98',   # Essential hypertension 原发性高血压
    '99',   # Hypertension with complications and secondary hypertension 有并发症和继发性高血压
    '101',  # Coronary atherosclerosis and other heart disease 冠状动脉粥样硬化和其他心脏病
    '102',  # Nonspecific chest pain 非特异性胸痛
    '103',  # Pulmonary heart disease 肺心病
    '104',  # Other and ill-defined heart disease 其他和未指明的心脏病
    '105',  # Conduction disorders 传导障碍
    '106',  # Cardiac dysrhythmias 心律失常
    '110',  # Occlusion or stenosis of precerebral arteries 颅前动脉闭塞或狭窄
    '111',  # Other and ill-defined cerebrovascular disease 其他和未指明的脑血管病
    '112',  # Transient cerebral ischemia 短暂性脑缺血
    '113',  # Late effects of cerebrovascular disease 脑血管病后遗症
    '114',  # Peripheral and visceral atherosclerosis 外周和内脏动脉粥样硬化
    '115',  # Aortic; peripheral; and visceral artery aneurysms 动脉瘤
    '117',  # Other circulatory disease 其他循环系统疾病
    '119',  # Varicose veins of lower extremity 下肢静脉曲张
    '120',  # Hemorrhoids 痔疮
    '121',  # Other diseases of veins and lymphatics 其他静脉和淋巴管疾病
    '123',  # Influenza 流感（非重症）
    '124',  # Acute and chronic tonsillitis 扁桃体炎
    '125',  # Acute bronchitis 急性支气管炎
    '126',  # Other upper respiratory infections 其他上呼吸道感染
    '127',  # Chronic obstructive pulmonary disease and bronchiectasis 慢性阻塞性肺病
    '128',  # Asthma 哮喘
    '130',  # Pleurisy; pneumothorax; pulmonary collapse 胸膜炎气胸肺不张
    '132',  # Lung disease due to external agents 外因性肺病
    '133',  # Other lower respiratory disease 其他下呼吸道疾病
    '134',  # Other upper respiratory disease 其他上呼吸道疾病
    '135',  # Intestinal infection 肠道感染（非严重）
    '136',  # Disorders of teeth and jaw 牙齿和颌骨疾病
    '137',  # Diseases of mouth; excluding dental 口腔疾病
    '138',  # Esophageal disorders 食管疾病
    '139',  # Gastroduodenal ulcer (except hemorrhage) 胃十二指肠溃疡
    '140',  # Gastritis and duodenitis 胃炎和十二指肠炎
    '141',  # Other disorders of stomach and duodenum 其他胃十二指肠疾病
    '142',  # Appendicitis and other appendiceal conditions 阑尾炎
    '143',  # Abdominal hernia 腹疝
    '144',  # Regional enteritis and ulcerative colitis 区域性肠炎和溃疡性结肠炎
    '145',  # Intestinal obstruction without hernia 肠梗阻
    '146',  # Diverticulosis and diverticulitis 憩室病
    '147',  # Anal and rectal conditions 肛门直肠疾病
    '149',  # Biliary tract disease 胆道疾病
    '150',  # Liver disease; alcohol-related 酒精性肝病
    '151',  # Other liver diseases 其他肝病
    '152',  # Pancreatic disorders (not diabetes) 胰腺疾病（非糖尿病）
    '154',  # Noninfectious gastroenteritis 非感染性胃肠炎
    '155',  # Other gastrointestinal disorders 其他消化系统疾病
    '156',  # Nephritis; nephrosis; renal sclerosis 肾炎肾病肾硬化
    '158',  # Chronic kidney disease 慢性肾病
    '161',  # Other diseases of kidney and ureters 其他肾脏输尿管疾病
    '162',  # Other diseases of bladder and urethra 其他膀胱尿道疾病
    '163',  # Genitourinary symptoms and ill-defined conditions 泌尿生殖系统症状
    '164',  # Hyperplasia of prostate 前列腺增生
    '165',  # Inflammatory conditions of male genital organs 男性生殖器官炎症
    '166',  # Other male genital disorders 其他男性生殖器官疾病
    '167',  # Nonmalignant breast conditions 良性乳腺疾病
    '168',  # Inflammatory diseases of female pelvic organs 女性盆腔器官炎症
    '169',  # Endometriosis 子宫内膜异位症
    '170',  # Prolapse of female genital organs 女性生殖器官脱垂
    '171',  # Menstrual disorders 月经失调
    '172',  # Ovarian cyst 卵巢囊肿
    '173',  # Menopausal disorders 更年期综合征
    '174',  # Female infertility 女性不孕
    '175',  # Other female genital disorders 其他女性生殖器官疾病
    '176',  # Contraceptive and procreative management 避孕和生育管理
    '181',  # Other complications of pregnancy 妊娠其他并发症
    '183',  # Hypertension complicating pregnancy 妊娠高血压
    '185',  # Prolonged pregnancy 过期妊娠
    '186',  # Diabetes complicating pregnancy 妊娠糖尿病
    '187',  # Malposition; malpresentation 胎位异常
    '188',  # Fetopelvic disproportion; obstruction 胎儿骨盆不对称
    '189',  # Previous C-section 剖宫产史
    '191',  # Polyhydramnios and other problems of amniotic cavity 羊水过多
    '192',  # Umbilical cord complication 脐带并发症
    '193',  # OB-related trauma to perineum and vulva 产科外伤
    '194',  # Forceps delivery 产钳助产
    '195',  # Other complications of birth; puerperium 产褥期并发症
    '196',  # Other pregnancy and delivery including normal 正常妊娠分娩
    '198',  # Other inflammatory condition of skin 其他皮肤炎症
    '199',  # Chronic ulcer of skin 慢性皮肤溃疡
    '200',  # Other skin disorders 其他皮肤疾病
    '202',  # Rheumatoid arthritis and related disease 类风湿关节炎
    '203',  # Osteoarthritis 骨关节炎
    '204',  # Other non-traumatic joint disorders 其他非创伤性关节疾病
    '205',  # Spondylosis; intervertebral disc disorders 脊柱病
    '206',  # Osteoporosis 骨质疏松
    '207',  # Pathological fracture 病理性骨折
    '208',  # Acquired foot deformities 获得性足畸形
    '209',  # Other acquired deformities 其他获得性畸形
    '210',  # Systemic lupus erythematosus and connective tissue disorders 系统性红斑狼疮
    '211',  # Other connective tissue disease 其他结缔组织病
    '212',  # Other bone disease and musculoskeletal deformities 其他骨病和肌肉骨骼畸形
    '213',  # Cardiac and circulatory congenital anomalies 先天性心血管畸形
    '214',  # Digestive congenital anomalies 先天性消化道畸形
    '215',  # Genitourinary congenital anomalies 先天性泌尿生殖系统畸形
    '216',  # Nervous system congenital anomalies 先天性神经系统畸形
    '217',  # Other congenital anomalies 其他先天畸形
    '218',  # Liveborn 活产
    '219',  # Short gestation; low birth weight 早产低体重
    '221',  # Respiratory distress syndrome 呼吸窘迫综合征
    '222',  # Hemolytic jaundice and perinatal jaundice 溶血性黄疸
    '224',  # Other perinatal conditions 其他围产期疾病
    '232',  # Sprains and strains 扭伤拉伤
    '237',  # Complication of device; implant or graft 装置植入物并发症
    '238',  # Complications of surgical procedures or medical care 医疗操作并发症
    '239',  # Superficial injury; contusion 浅表损伤挫伤
    '244',  # Other injuries and conditions due to external causes 其他外因疾病
    '246',  # Fever of unknown origin 不明原因发热
    '247',  # Lymphadenitis 淋巴结炎
    '254',  # Rehabilitation care; fitting of prostheses 康复护理
    '255',  # Administrative/social admission 行政/社会入院
    '256',  # Medical examination/evaluation 医学检查评估
    '257',  # Other aftercare 其他术后护理
    '258',  # Other screening for suspected conditions 其他疑似疾病筛查
    '259',  # Residual codes; unclassified 残余代码未分类
    '260',  # E Codes: All (external causes of injury and poisoning) 外因代码

    '2615', # E Codes: Suffocation 窒息
    '2616', # E Codes: Adverse effects of medical care 医疗不良反应
    '2617', # E Codes: Adverse effects of medical drugs 药物不良反应
    '2618', # E Codes: Other specified and classifiable 其他可分类外因
    '2619', # E Codes: Other specified; NEC 其他特指外因
    '2620', # E Codes: Unspecified 未指明外因
    '2621'  # E Codes: Place of occurrence 发生地点
}

# 创建数据结构
ccs_data = [
    ('.Z', 'Overall'),
    ('.', 'No diagnosis'),
    ('.A', 'Invalid diagnosis'),
    ('1', 'Tuberculosis'),
    ('2', 'Septicemia (except in labor)'),
    ('3', 'Bacterial infection; unspecified site'),
    ('4', 'Mycoses'),
    ('5', 'HIV infection'),
    ('6', 'Hepatitis'),
    ('7', 'Viral infection'),
    ('8', 'Other infections; including parasitic'),
    ('9', 'Sexually transmitted infections (not HIV or hepatitis)'),
    ('10', 'Immunizations and screening for infectious disease'),
    ('11', 'Cancer of head and neck'),
    ('12', 'Cancer of esophagus'),
    ('13', 'Cancer of stomach'),
    ('14', 'Cancer of colon'),
    ('15', 'Cancer of rectum and anus'),
    ('16', 'Cancer of liver and intrahepatic bile duct'),
    ('17', 'Cancer of pancreas'),
    ('18', 'Cancer of other GI organs; peritoneum'),
    ('19', 'Cancer of bronchus; lung'),
    ('20', 'Cancer; other respiratory and intrathoracic'),
    ('21', 'Cancer of bone and connective tissue'),
    ('22', 'Melanomas of skin'),
    ('23', 'Other non-epithelial cancer of skin'),
    ('24', 'Cancer of breast'),
    ('25', 'Cancer of uterus'),
    ('26', 'Cancer of cervix'),
    ('27', 'Cancer of ovary'),
    ('28', 'Cancer of other female genital organs'),
    ('29', 'Cancer of prostate'),
    ('30', 'Cancer of testis'),
    ('31', 'Cancer of other male genital organs'),
    ('32', 'Cancer of bladder'),
    ('33', 'Cancer of kidney and renal pelvis'),
    ('34', 'Cancer of other urinary organs'),
    ('35', 'Cancer of brain and nervous system'),
    ('36', 'Cancer of thyroid'),
    ('37', 'Hodgkin`s disease'),
    ('38', 'Non-Hodgkin`s lymphoma'),
    ('39', 'Leukemias'),
    ('40', 'Multiple myeloma'),
    ('41', 'Cancer; other and unspecified primary'),
    ('42', 'Secondary malignancies'),
    ('43', 'Malignant neoplasm without specification of site'),
    ('44', 'Neoplasms of unspecified nature or uncertain behavior'),
    ('45', 'Maintenance chemotherapy; radiotherapy'),
    ('46', 'Benign neoplasm of uterus'),
    ('47', 'Other and unspecified benign neoplasm'),
    ('48', 'Thyroid disorders'),
    ('49', 'Diabetes mellitus without complication'),
    ('50', 'Diabetes mellitus with complications'),
    ('51', 'Other endocrine disorders'),
    ('52', 'Nutritional deficiencies'),
    ('53', 'Disorders of lipid metabolism'),
    ('54', 'Gout and other crystal arthropathies'),
    ('55', 'Fluid and electrolyte disorders'),
    ('56', 'Cystic fibrosis'),
    ('57', 'Immunity disorders'),
    ('58', 'Other nutritional; endocrine; and metabolic disorders'),
    ('59', 'Deficiency and other anemia'),
    ('60', 'Acute posthemorrhagic anemia'),
    ('61', 'Sickle cell anemia'),
    ('62', 'Coagulation and hemorrhagic disorders'),
    ('63', 'Diseases of white blood cells'),
    ('64', 'Other hematologic conditions'),
    ('650', 'Adjustment disorders'),
    ('651', 'Anxiety disorders'),
    ('652', 'Attention-deficit, conduct, and disruptive behavior disorders'),
    ('653', 'Delirium, dementia, and amnestic and other cognitive disorders'),
    ('654', 'Developmental disorders'),
    ('655', 'Disorders usually diagnosed in infancy, childhood, or adolescence'),
    ('656', 'Impulse control disorders, NEC'),
    ('657', 'Mood disorders'),
    ('658', 'Personality disorders'),
    ('659', 'Schizophrenia and other psychotic disorders'),
    ('660', 'Alcohol-related disorders'),
    ('661', 'Substance-related disorders'),
    ('662', 'Suicide and intentional self-inflicted injury'),
    ('663', 'Screening and history of mental health and substance abuse codes'),
    ('670', 'Miscellaneous mental health disorders'),
    ('76', 'Meningitis (except that caused by tuberculosis or sexually transmitted disease)'),
    ('77', 'Encephalitis (except that caused by tuberculosis or sexually transmitted disease)'),
    ('78', 'Other CNS infection and poliomyelitis'),
    ('79', 'Parkinson`s disease'),
    ('80', 'Multiple sclerosis'),
    ('81', 'Other hereditary and degenerative nervous system conditions'),
    ('82', 'Paralysis'),
    ('83', 'Epilepsy; convulsions'),
    ('84', 'Headache; including migraine'),
    ('85', 'Coma; stupor; and brain damage'),
    ('86', 'Cataract'),
    ('87', 'Retinal detachments; defects; vascular occlusion; and retinopathy'),
    ('88', 'Glaucoma'),
    ('89', 'Blindness and vision defects'),
    ('90', 'Inflammation; infection of eye (except that caused by tuberculosis or sexually transmitteddisease)'),
    ('91', 'Other eye disorders'),
    ('92', 'Otitis media and related conditions'),
    ('93', 'Conditions associated with dizziness or vertigo'),
    ('94', 'Other ear and sense organ disorders'),
    ('95', 'Other nervous system disorders'),
    ('96', 'Heart valve disorders'),
    ('97', 'Peri-; endo-; and myocarditis; cardiomyopathy (except that caused by tuberculosis or sexually transmitted disease)'),
    ('98', 'Essential hypertension'),
    ('99', 'Hypertension with complications and secondary hypertension'),
    ('100', 'Acute myocardial infarction'),
    ('101', 'Coronary atherosclerosis and other heart disease'),
    ('102', 'Nonspecific chest pain'),
    ('103', 'Pulmonary heart disease'),
    ('104', 'Other and ill-defined heart disease'),
    ('105', 'Conduction disorders'),
    ('106', 'Cardiac dysrhythmias'),
    ('107', 'Cardiac arrest and ventricular fibrillation'),
    ('108', 'Congestive heart failure; nonhypertensive'),
    ('109', 'Acute cerebrovascular disease'),
    ('110', 'Occlusion or stenosis of precerebral arteries'),
    ('111', 'Other and ill-defined cerebrovascular disease'),
    ('112', 'Transient cerebral ischemia'),
    ('113', 'Late effects of cerebrovascular disease'),
    ('114', 'Peripheral and visceral atherosclerosis'),
    ('115', 'Aortic; peripheral; and visceral artery aneurysms'),
    ('116', 'Aortic and peripheral arterial embolism or thrombosis'),
    ('117', 'Other circulatory disease'),
    ('118', 'Phlebitis; thrombophlebitis and thromboembolism'),
    ('119', 'Varicose veins of lower extremity'),
    ('120', 'Hemorrhoids'),
    ('121', 'Other diseases of veins and lymphatics'),
    ('122', 'Pneumonia (except that caused by tuberculosis or sexually transmitted disease)'),
    ('123', 'Influenza'),
    ('124', 'Acute and chronic tonsillitis'),
    ('125', 'Acute bronchitis'),
    ('126', 'Other upper respiratory infections'),
    ('127', 'Chronic obstructive pulmonary disease and bronchiectasis'),
    ('128', 'Asthma'),
    ('129', 'Aspiration pneumonitis; food/vomitus'),
    ('130', 'Pleurisy; pneumothorax; pulmonary collapse'),
    ('131', 'Respiratory failure; insufficiency; arrest (adult)'),
    ('132', 'Lung disease due to external agents'),
    ('133', 'Other lower respiratory disease'),
    ('134', 'Other upper respiratory disease'),
    ('135', 'Intestinal infection'),
    ('136', 'Disorders of teeth and jaw'),
    ('137', 'Diseases of mouth; excluding dental'),
    ('138', 'Esophageal disorders'),
    ('139', 'Gastroduodenal ulcer (except hemorrhage)'),
    ('140', 'Gastritis and duodenitis'),
    ('141', 'Other disorders of stomach and duodenum'),
    ('142', 'Appendicitis and other appendiceal conditions'),
    ('143', 'Abdominal hernia'),
    ('144', 'Regional enteritis and ulcerative colitis'),
    ('145', 'Intestinal obstruction without hernia'),
    ('146', 'Diverticulosis and diverticulitis'),
    ('147', 'Anal and rectal conditions'),
    ('148', 'Peritonitis and intestinal abscess'),
    ('149', 'Biliary tract disease'),
    ('150', 'Liver disease; alcohol-related'),
    ('151', 'Other liver diseases'),
    ('152', 'Pancreatic disorders (not diabetes)'),
    ('153', 'Gastrointestinal hemorrhage'),
    ('154', 'Noninfectious gastroenteritis'),
    ('155', 'Other gastrointestinal disorders'),
    ('156', 'Nephritis; nephrosis; renal sclerosis'),
    ('157', 'Acute and unspecified renal failure'),
    ('158', 'Chronic kidney disease'),
    ('159', 'Urinary tract infections'),
    ('160', 'Calculus of urinary tract'),
    ('161', 'Other diseases of kidney and ureters'),
    ('162', 'Other diseases of bladder and urethra'),
    ('163', 'Genitourinary symptoms and ill-defined conditions'),
    ('164', 'Hyperplasia of prostate'),
    ('165', 'Inflammatory conditions of male genital organs'),
    ('166', 'Other male genital disorders'),
    ('167', 'Nonmalignant breast conditions'),
    ('168', 'Inflammatory diseases of female pelvic organs'),
    ('169', 'Endometriosis'),
    ('170', 'Prolapse of female genital organs'),
    ('171', 'Menstrual disorders'),
    ('172', 'Ovarian cyst'),
    ('173', 'Menopausal disorders'),
    ('174', 'Female infertility'),
    ('175', 'Other female genital disorders'),
    ('176', 'Contraceptive and procreative management'),
    ('177', 'Spontaneous abortion'),
    ('178', 'Induced abortion'),
    ('179', 'Postabortion complications'),
    ('180', 'Ectopic pregnancy'),
    ('181', 'Other complications of pregnancy'),
    ('182', 'Hemorrhage during pregnancy; abruptio placenta; placenta previa'),
    ('183', 'Hypertension complicating pregnancy; childbirth and the puerperium'),
    ('184', 'Early or threatened labor'),
    ('185', 'Prolonged pregnancy'),
    ('186', 'Diabetes or abnormal glucose tolerance complicating pregnancy; childbirth; or the puerperium'),
    ('187', 'Malposition; malpresentation'),
    ('188', 'Fetopelvic disproportion; obstruction'),
    ('189', 'Previous C-section'),
    ('190', 'Fetal distress and abnormal forces of labor'),
    ('191', 'Polyhydramnios and other problems of amniotic cavity'),
    ('192', 'Umbilical cord complication'),
    ('193', 'OB-related trauma to perineum and vulva'),
    ('194', 'Forceps delivery'),
    ('195', 'Other complications of birth; puerperium affecting management of mother'),
    ('196', 'Other pregnancy and delivery including normal'),
    ('197', 'Skin and subcutaneous tissue infections'),
    ('198', 'Other inflammatory condition of skin'),
    ('199', 'Chronic ulcer of skin'),
    ('200', 'Other skin disorders'),
    ('201', 'Infective arthritis and osteomyelitis (except that caused by tuberculosis or sexually transmitted disease)'),
    ('202', 'Rheumatoid arthritis and related disease'),
    ('203', 'Osteoarthritis'),
    ('204', 'Other non-traumatic joint disorders'),
    ('205', 'Spondylosis; intervertebral disc disorders; other back problems'),
    ('206', 'Osteoporosis'),
    ('207', 'Pathological fracture'),
    ('208', 'Acquired foot deformities'),
    ('209', 'Other acquired deformities'),
    ('210', 'Systemic lupus erythematosus and connective tissue disorders'),
    ('211', 'Other connective tissue disease'),
    ('212', 'Other bone disease and musculoskeletal deformities'),
    ('213', 'Cardiac and circulatory congenital anomalies'),
    ('214', 'Digestive congenital anomalies'),
    ('215', 'Genitourinary congenital anomalies'),
    ('216', 'Nervous system congenital anomalies'),
    ('217', 'Other congenital anomalies'),
    ('218', 'Liveborn'),
    ('219', 'Short gestation; low birth weight; and fetal growth retardation'),
    ('220', 'Intrauterine hypoxia and birth asphyxia'),
    ('221', 'Respiratory distress syndrome'),
    ('222', 'Hemolytic jaundice and perinatal jaundice'),
    ('223', 'Birth trauma'),
    ('224', 'Other perinatal conditions'),
    ('225', 'Joint disorders and dislocations; trauma-related'),
    ('226', 'Fracture of neck of femur (hip)'),
    ('227', 'Spinal cord injury'),
    ('228', 'Skull and face fractures'),
    ('229', 'Fracture of upper limb'),
    ('230', 'Fracture of lower limb'),
    ('231', 'Other fractures'),
    ('232', 'Sprains and strains'),
    ('233', 'Intracranial injury'),
    ('234', 'Crushing injury or internal injury'),
    ('235', 'Open wounds of head; neck; and trunk'),
    ('236', 'Open wounds of extremities'),
    ('237', 'Complication of device; implant or graft'),
    ('238', 'Complications of surgical procedures or medical care'),
    ('239', 'Superficial injury; contusion'),
    ('240', 'Burns'),
    ('241', 'Poisoning by psychotropic agents'),
    ('242', 'Poisoning by other medications and drugs'),
    ('243', 'Poisoning by nonmedicinal substances'),
    ('244', 'Other injuries and conditions due to external causes'),
    ('245', 'Syncope'),
    ('246', 'Fever of unknown origin'),
    ('247', 'Lymphadenitis'),
    ('248', 'Gangrene'),
    ('249', 'Shock'),
    ('250', 'Nausea and vomiting'),
    ('251', 'Abdominal pain'),
    ('252', 'Malaise and fatigue'),
    ('253', 'Allergic reactions'),
    ('254', 'Rehabilitation care; fitting of prostheses; and adjustment of devices'),
    ('255', 'Administrative/social admission'),
    ('256', 'Medical examination/evaluation'),
    ('257', 'Other aftercare'),
    ('258', 'Other screening for suspected conditions (not mental disorders or infectious disease)'),
    ('259', 'Residual codes; unclassified'),
    ('260', 'E Codes: All (external causes of injury and poisoning)'),
    ('2601', 'E Codes: Cut/pierceb'),
    ('2602', 'E Codes: Drowning/submersion'),
    ('2603', 'E Codes: Fall'),
    ('2604', 'E Codes: Fire/burn'),
    ('2605', 'E Codes: Firearm'),
    ('2606', 'E Codes: Machinery'),
    ('2607', 'E Codes: Motor vehicle traffic (MVT)'),
    ('2608', 'E Codes: Pedal cyclist; not MVT'),
    ('2609', 'E Codes: Pedestrian; not MVT'),
    ('2610', 'E Codes: Transport; not MVT'),
    ('2611', 'E Codes: Natural/environment'),
    ('2612', 'E Codes: Overexertion'),
    ('2613', 'E Codes: Poisoning'),
    ('2614', 'E Codes: Struck by; against'),
    ('2615', 'E Codes: Suffocation'),
    ('2616', 'E Codes: Adverse effects of medical care'),
    ('2617', 'E Codes: Adverse effects of medical drugs'),
    ('2618', 'E Codes: Other specified and classifiable'),
    ('2619', 'E Codes: Other specified; NEC'),
    ('2620', 'E Codes: Unspecified'),
    ('2621', 'E Codes: Place of occurrence')
]

# 筛选急症和非急症
急症列表 = [(code, desc) for code, desc in ccs_data if code in 急症编码]
非急症列表 = [(code, desc) for code, desc in ccs_data if code in 非急症编码]

# 输出结果
print("=== 急症编码列表 ===")
for code, desc in 急症列表:
    print(f"{code}\t{desc}")
print(f"\n急症总数: {len(急症列表)}")

print("\n=== 非急症编码列表 ===")
for code, desc in 非急症列表:
    print(f"{code}\t{desc}")
print(f"\n非急症总数: {len(非急症列表)}")

print(f"\n=== 验证 ===")
print(f"急症总数 + 非急症总数 = {len(急症列表)} + {len(非急症列表)} = {len(急症列表) + len(非急症列表)}")
print(f"总编码数: {len(ccs_data)}")
print(f"是否匹配: {'是' if len(急症列表) + len(非急症列表) == len(ccs_data) else '否'}")