#pragma once

#include "exanima/training.h"
#include "layout.h"

namespace exanima::detail {

double loss_and_gradient(Layout layout, const std::vector<float>& parameters,
                         const Demonstration& example, std::vector<float>& hidden,
                         std::vector<float>& output, std::vector<float>& gradient);

TrainingResult fit_model(const ModelSpec& spec, const std::vector<Demonstration>& examples,
                         const TrainingOptions& options, std::vector<double>* loss_history);
void save_model_files(const Model& model, const std::filesystem::path& directory,
                      const std::string& loss_history);

}  // namespace exanima::detail
