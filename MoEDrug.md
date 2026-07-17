5.27
重写了MoE模块
数据预处理阶段，加入experts字段加不上，服务器问题
loss计算加入了专家解耦损失


问题：
后面的visit权重大，这个公式默认离当前越近越重要，但如果visit间距很不规则，可能要按真实时间戳调整。
下一步：不计划解决这个问题，不关键。

问题：从feature_key中获取到的嵌入向量如何应用在专家选择上。
下一步：搞清楚从feature_key中获取到的嵌入向量是什么，它与ICD编码和专家选择的关系是什么。
feature_key是con,pro,drug。一开始con,pro,drug经过tokenizer有了对应的数字编码关系，每个对应一个embedding层，将这种对应的数字编码关系转变为pytorch能够输入的向量。当一个病人的数据被通过batch_data输入之后，batch_data_3D就会根据每个病人的[patient,visit,event]实现由编码--->索引--->向量的转变，三级嵌套结构里面的编码都被替换为向量，这样每个病人的con,pro,drug就都对应成为了向量，这些向量最终会进入GRU。

问题：伪代码是如何利用feature_key的
下一步：搞清楚伪代码在使用feature_key上的技巧。这种技巧对应了什么样的专家选择想法。

问题：con和pro的编码在csv文件里代表什么，中间经过了哪些处理，在进入模型时的编码含义是什么
con:idx =273
pro:idx=204

问题：CCSCM专家选择模块缺少tokenizer映射表，注释了之前的专家选择代码