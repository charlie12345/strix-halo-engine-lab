#pragma once

#include "strix/serve/api.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/serial_session_owner.hpp"

namespace strix::serve {

// Composes the standard API with a serial native engine and its logical owner.
class SerialSessionService final : public SessionService {
public:
    SerialSessionService(ApiConfig config, std::shared_ptr<const ApiTokenizer> tokenizer,
                         std::unique_ptr<GenerationEngine> engine)
        : tokenizer_(std::move(tokenizer)), engine_(std::move(engine)),
          owner_(queue_, *engine_), api_(std::move(config), ApiTokenizerBinding(tokenizer_),
                                         queue_, engine_->context_tokens(), false) {}

    SessionRuntime& runtime() override { return owner_.runtime(); }
    void handle(const HttpRequest& request, HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    std::shared_ptr<const ApiTokenizer> tokenizer_;
    std::unique_ptr<GenerationEngine> engine_;
    GenerationQueue queue_;
    SerialSessionOwner owner_;
    ApiService api_;
};

}  // namespace strix::serve
