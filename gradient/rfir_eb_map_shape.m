function result = rfir_eb_map_shape(component, transform, order)
% Apply a parameter-independent linear map to a kernel and its derivatives.
result.v = transform(component.v);
result.d = cell(1, 2);
result.h = cell(2, 2);
if order >= 1
    for j = 1:2
        result.d{j} = transform(component.d{j});
    end
end
if order >= 2
    for j = 1:2
        for k = j:2
            result.h{j, k} = transform(component.h{j, k});
            result.h{k, j} = result.h{j, k};
        end
    end
end
end
