def remove_stopwords(tokens: list, stopwords: list) -> list:
    stopwords_set = set(stopwords)

    result = []

    for token in tokens:
        if token not in stopwords_set:
            result.append(token)

    return result