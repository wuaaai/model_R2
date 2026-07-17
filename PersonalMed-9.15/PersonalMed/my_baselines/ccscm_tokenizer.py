import os
import pickle
from pyhealth.medcode.inner_map import InnerMap

class CCSCM(InnerMap):
    def __init__(self, **kwargs):
        super(CCSCM, self).__init__(vocabulary="CCSCM", **kwargs)

class CCSCMTokenizer:
    def __init__(self, cache_dir="/home/workstation/guanY/PersonalMed-9.15/PersonalMed/data/cache"):
        """
        初始化CCSCM tokenizer
        
        参数:
            cache_dir: 缓存目录路径
        """
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_file = os.path.join(self.cache_dir, "ccscm_cache.pkl")
        
        # 尝试从缓存加载
        if self._load_from_cache():
            print("从缓存加载CCSCM映射数据")
        else:
            print("从网络加载CCSCM映射数据并缓存")
            self._download_and_cache()
    
    def _load_from_cache(self):
        """尝试从本地缓存加载数据"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    data = pickle.load(f)
                    self.mapper = data["mapper"]
                    self.vocab = data["vocab"]
                    self.code2idx = data["code2idx"]
                    self.idx2code = data["idx2code"]
                return True
            except:
                return False
        return False
    
    def _download_and_cache(self):
        """从网络下载数据并缓存到本地"""
        # 初始化映射器
        self.mapper = CCSCM(refresh_cache=True)
        _ = self.mapper.lookup("10")  # 触发加载
        
        # 构建词汇表
        self.vocab = sorted(list(self.mapper.graph.nodes))
        self.code2idx = {code: idx for idx, code in enumerate(self.vocab)}
        self.idx2code = {idx: code for code, idx in self.code2idx.items()}
        
        # 保存到缓存
        with open(self.cache_file, "wb") as f:
            pickle.dump({
                "mapper": self.mapper,
                "vocab": self.vocab,
                "code2idx": self.code2idx,
                "idx2code": self.idx2code
            }, f)
    
    def encode(self, codes):
        """编码：CCSCM编码列表 → 索引列表"""
        return [self.code2idx.get(code, None) for code in codes]

    def decode(self, indices):
        """解码：索引列表 → CCSCM编码列表"""
        return [self.idx2code.get(idx, None) for idx in indices]

    def lookup_name(self, code):
        """查询CCSCM编码对应类别名称"""
        return self.mapper.lookup(code)

if __name__ == "__main__":
    # 初始化tokenizer，会自动检查缓存
    tokenizer = CCSCMTokenizer()
    
    print(f"CCSCM类别总数: {len(tokenizer.vocab)}")
    print(f"前10个类别编码示例: {tokenizer.vocab[:10]}")

    # 测试编码和解码
    test_codes = ["10", "20", "100"]  
    encoded = tokenizer.encode(test_codes)
    print(f"编码结果: {encoded}")
    decoded = tokenizer.decode(encoded)
    print(f"解码结果: {decoded}")

    # 查询类别名称
    for code in test_codes:
        print(f"编码 {code} 的类别名称: {tokenizer.lookup_name(code)}")