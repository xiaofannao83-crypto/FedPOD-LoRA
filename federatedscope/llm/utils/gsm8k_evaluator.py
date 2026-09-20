import re
import logging

logger = logging.getLogger(__name__)


_NUMBER_PATTERN = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')

def extract_answer(output):
    """
    从模型输出中提取答案数值
    GSM8K格式：答案通常在最后一行，以#### 开头
    """
    try:
        lines = output.strip().split('\n')
        for line in reversed(lines):
            line = line.strip()
            if line.startswith('####'):
                answer_str = line[4:].strip()
                answer_str = answer_str.replace(',', '')
                try:
                    return float(answer_str)
                except ValueError:
                    return answer_str
        
        for line in reversed(lines):
            line = line.strip()
            numbers = re.findall(r'[-+]?\d*\.?\d+', line)
            if numbers:
                try:
                    return float(numbers[-1])
                except ValueError:
                    pass
        
        return None
    except Exception as e:
        logger.error(f"提取答案失败: {e}")
        return None

def normalize_answer(answer):
    """
    标准化答案格式，去除无关字符
    """
    if answer is None:
        return None

    if isinstance(answer, (int, float)):
        return float(answer)

    answer_str = str(answer).strip()
    if not answer_str:
        return None

    normalized = answer_str.replace(',', '').replace('$', '').strip()

    try:
        return float(normalized)
    except ValueError:
        pass

    matches = _NUMBER_PATTERN.findall(normalized)
    if matches:
        try:
            return float(matches[-1])
        except ValueError:
            return None

    logger.debug(f"标准化答案失败，未提取到数字: {answer_str[:120]}")
    return None

def evaluate_gsm8k(predictions, references):
    """
    计算GSM8K预测准确率
    
    Args:
        predictions: 模型预测结果列表
        references: 参考答案列表
    
    Returns:
        accuracy: 准确率 (0-1)
    """
    if len(predictions) != len(references):
        logger.error(f"预测数量与参考数量不匹配: {len(predictions)} != {len(references)}")
        return 0.0
    
    correct = 0
    total = len(predictions)
    skipped = 0
    
    for pred, ref in zip(predictions, references):
        pred_answer = normalize_answer(extract_answer(pred))
        ref_answer = normalize_answer(extract_answer(ref))
        
        if pred_answer is not None and ref_answer is not None:
            if abs(pred_answer - ref_answer) < 1e-6:
                correct += 1
        else:
            skipped += 1
        
    accuracy = correct / total if total > 0 else 0.0
    if skipped > 0:
        logger.info(f"GSM8K评估: 跳过 {skipped}/{total} 个无法解析为数值的样本")
    logger.info(f"GSM8K评估: 正确 {correct}/{total}, 准确率: {accuracy:.4f}")
    return accuracy
